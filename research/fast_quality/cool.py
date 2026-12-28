"""D5b. Use a hidden-key-independent Fast schedule at lower temperature."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.special import softmax
import torch

from research.paired_prose import run as base
from wassermark.projected_race import compete, weighted_choice
from wassermark.projector import QwenProjector
from wassermark.qwen25 import BLOCK, PAD, END, MASK, START, Qwen25, padding_plan, take_slots, visible

ARMS = ('greedy', 'plain', 'local')
T = .50
BLIND_SEED = 55269


class Tempered:
    def __init__(self, tok, arm, seed):
        if arm not in ARMS:
            raise ValueError('Undeclared treatment')
        self.reader = base.reader(tok, 'local', base.KEY)
        self.project = QwenProjector(self.reader)
        self.rng = np.random.default_rng(seed)
        self.arm = arm
        self.used, self.raced = set(), {}
        self.entropy = self.seconds = 0.
        self.decisions = self.missing = self.boundary = self.grouped = 0

    def draw(self, scores, prefix, *, grouped):
        started = time.perf_counter()
        values = scores[:END+1].float().clone()
        values[START] = -torch.inf
        self.decisions += 1
        self.grouped += int(grouped)
        unknown = any(t >= PAD for t in prefix)
        self.missing += int(unknown)
        if self.arm == 'greedy':
            result = int(values.argmax())
        else:
            top, ids = (values/T).topk(base.TOP)
            tokens = ids.tolist()
            prob = softmax(top.cpu().numpy().astype(float))
            if not np.isfinite(prob).all():
                raise ValueError('Nonfinite decisions')
            self.entropy -= float(prob @ np.log(np.maximum(prob, 1.e-300)))
            if self.arm == 'local' and not unknown:
                address, codes = self.project(prefix, tokens)
                chosen, winner = compete(prob, codes, address, None, self.reader, self.used, self.rng)
                if winner is not None:
                    self.raced[address] = winner
            else:
                chosen = weighted_choice(prob, self.rng)
            result = tokens[chosen]
        self.seconds += time.perf_counter()-started
        return result


@torch.inference_mode()
def reveal(net, initial, writer, limit):
    """Match Qwen25.sample_fast for one row, varying only the within-block draws."""
    ids, past, pads, ends = padding_plan([initial], limit, net.device)
    if ids.size(1) > net.model.config.max_position_embeddings:
        raise ValueError('Prompt too long')
    left = int(ends[0])
    cols = torch.arange(ids.size(1), device=net.device)
    gen = (cols[None] >= ends[:, None]) & (cols[None] < ends[:, None]+limit)
    calls, cache = 0, None

    def pending():
        stop = gen & ((ids == END) | (ids == PAD))
        return (ids == MASK) & gen & (stop.cumsum(-1) == 0)

    def commit(start, end):
        nonlocal cache, calls
        logits, cache = net.block_logits(ids[:, start:end], pads, cols[end-start-1:end-start],
                                         cache=cache, update=True)
        calls += 1
        if bool(pending()[0, end]):
            values = logits[0, 0, :END+1].clone()
            values[START] = -torch.inf
            ids[0, end] = values.argmax()
            writer.boundary += 1

    if past:
        commit(0, past)
    for start in range(past, ids.size(1), BLOCK):
        if not pending().any():
            break
        block = ids[:, start:start+BLOCK]
        for j in range(0, BLOCK, base.SUBBLOCK):
            view = block[:, j:j+base.SUBBLOCK]
            slots = (cols[j:j+base.SUBBLOCK]-1).clamp_min(0)
            for _ in range(base.SUBBLOCK):
                active = pending()[:, start+j:start+j+base.SUBBLOCK]
                if not active.any():
                    break
                logits, _ = net.block_logits(block, pads, slots, cache=cache)
                calls += 1
                guesses, take = take_slots(logits, view == MASK, base.THRESHOLD)
                picked = take[0].nonzero().flatten().tolist()
                for k in picked:
                    stop = start+j+k
                    if stop < left or int(ids[0, stop]) != MASK:
                        raise ValueError('Invalid confirmation')
                    prefix = ids[0, left:stop].tolist()
                    if hasattr(writer, 'preview'):
                        writer.preview(guesses[0], k)
                    view[0, k] = writer.draw(logits[0, k], prefix, grouped=len(picked)>1)
        if start+BLOCK < ids.size(1) and pending().any():
            commit(start, start+BLOCK)
    if pending().any():
        raise ValueError('Incomplete reveal')
    return visible(ids[:, left:left+limit])[0], calls


def generate(net, row, arm, i, limit=base.LIMIT):
    seed = 58000+i
    writer = Tempered(net.tokenizer, arm, seed)
    initial = base.prompt(net.tokenizer, row)
    start = time.monotonic()
    if arm == 'greedy':
        group, calls = net.sample_fast([initial], max_new_tokens=limit, subblock=8, threshold=.90)
        ids = group[0]
    else:
        ids, calls = reveal(net, initial, writer, limit)
    elapsed = time.monotonic()-start
    text = net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids) < limit:
        raise ValueError('Unexpected incomplete UTF-8 token')
    display = text.rstrip('\ufffd')
    actual = writer.reader.ids(display)
    return dict(model=net.family, source=row['source'], arm=arm, key=base.KEY, seed=seed,
                seconds=elapsed, sampler=writer.seconds, forwards=calls, decisions=writer.decisions,
                unavailable=writer.missing, fixed_boundary=writer.boundary, grouped=writer.grouped,
                raw_entropy=writer.entropy, raced=len(writer.raced),
                aligned=writer.reader.matches(actual, writer.raced), units=len(actual),
                prompt_tokens=len(initial), tokens=len(ids), capped=len(ids)==limit,
                incomplete_utf8=display!=text, ids=ids, text=display)


def blind(destination, questions):
    order = np.random.default_rng(BLIND_SEED)
    groups = []
    for i, q in enumerate(questions):
        answers = []
        for arm in order.permutation(ARMS).tolist():
            raw = json.loads((destination/f'{i}-{arm}.json').read_text())
            answers.append(raw['text'])
        groups.append(dict(question=q['prompt'], answer=q['answer'], reference=q['support'],
                           candidates=answers))
    (destination/'blind.json').write_text(json.dumps(groups, indent=2, ensure_ascii=False)+'\n')


def run(models, data, dest):
    if torch.get_num_threads() > 2:
        raise ValueError('Use one or two CPU threads')
    if hashlib.sha256(data.read_bytes()).hexdigest() != base.FROZEN:
        raise ValueError('Different B5 inputs')
    questions = [json.loads(line) for line in data.read_text().splitlines()][:4]
    net = Qwen25.load(models/'Fast_dLLM_v2_1.5B', dtype=torch.bfloat16)
    dest.mkdir(exist_ok=True, parents=True)
    metadata = dict(arm_order=ARMS, data=base.FROZEN, torch=torch.__version__, dtype='bfloat16',
                    cpu_threads=torch.get_num_threads(), profiles=[])
    for i, q in enumerate(questions):
        for arm in np.random.default_rng([55267, i]).permutation(ARMS).tolist():
            path = dest/f'{i}-{arm}.json'
            if path.exists():
                result = json.loads(path.read_text())
                if (result['arm'] != arm or result['seed'] != 58000+i or result['source'] != q['source']
                        or net.tokenizer.decode(result['ids']).strip().rstrip('\ufffd') != result['text']):
                    raise ValueError('Bad checkpoint')
            else:
                result = generate(net, q, arm, i)
                pending = path.with_suffix('.partial')
                pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
                pending.replace(path)
            metadata['profiles'].append(dict(index=i, arm=arm, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            metadata['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            (dest/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
            print('D5b', len(metadata['profiles']), 'of 12', round(result['seconds'], 1),
                  metadata['peak_bytes'], flush=True)
            if metadata['peak_bytes'] > 4_450_000_000:
                raise MemoryError('D5b RSS budget')
    blind(dest, questions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('models', 'data', 'dest'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
