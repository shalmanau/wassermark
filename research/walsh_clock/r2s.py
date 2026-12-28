"""One fixed six-question S5/S5-L pilot. See R2S_PLAN.md for the decision rule."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.special import softmax
import torch

from research.paired_prose import run as base
from wassermark.clock_race import Classes
from wassermark.qwen25 import BLOCK, END, MASK, PAD, START, Qwen25, padding_plan
from wassermark.walsh_clock import WalshClock
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text

SPEC = json.loads((Path(__file__).resolve().parents[1]/'length/sources.json').read_text())
SYSTEM = SPEC['long']
FROZEN = '65af68ca95393e3e99ffbffad60ee746e1cc12f7ec8b3ede5ecda5a812a4e6bc'
LIMIT = 384
KEYS = (3211, 3253, 3299)
ARMS = ('plain', 'clock8', 'clock16', 'local8', 'local16')
MODELS = {'ar': 'Qwen2.5-1.5B-Instruct', 'fast': 'Fast_dLLM_v2_1.5B'}
if (SPEC['files']['pilot']['sha256'] != FROZEN or
        (base.TEMP, base.TOP, base.THRESHOLD, base.SUBBLOCK, BLOCK) != (.85, 64, .90, 8, 32)):
    raise ValueError('Mismatched R2S profile')


def secret(key):
    return np.random.default_rng([8, key]).bytes(32)


def parameters(arm, i):
    if arm not in ARMS or not 0 <= i < 6:
        raise ValueError('Undeclared arm or question')
    if arm == 'plain':
        return 'plain', 0, None
    bits = int(arm[5:])
    payload = int(np.random.default_rng([55044, bits, i]).integers(1 << bits))
    return arm[:5], bits, payload


def prompt_width(initial, limit, max_context):
    """Check all block boundaries including a partially occupied first block."""
    ids, past, pads, ends = padding_plan([initial], limit, 'cpu')
    n = len(initial)
    width = ((n+limit+BLOCK-1)//BLOCK)*BLOCK
    if not (width <= max_context and ids.shape == (1, width) and
            int(pads[0]) == 0 and int(ends[0]) == n and past == n//BLOCK*BLOCK and
            ids[0, :n].tolist() == initial and bool((ids[0, n:] == MASK).all())):
        raise ValueError('Long prompt does not fit the Fast schedule')
    return width


class Trial:
    def __init__(self, field, seed):
        self.local = isinstance(field, WalshLocal)
        self.writer = field.sampler(np.random.default_rng(seed))
        self.entropy = self.seconds = 0.
        self.forwards = self.decisions = self.no_neighbor = self.off_prefix = 0

    def draw(self, scores, position, prefix):
        start = time.perf_counter()
        if position != len(prefix):
            raise ValueError('Inconsistent partial generation')
        self.decisions += 1
        self.off_prefix += int(any(t >= PAD for t in prefix))
        self.no_neighbor += int(bool(prefix) and prefix[-1] >= PAD)
        values = scores[:END+1].float().clone()
        values[START] = -torch.inf
        values.div_(base.TEMP)
        logits, ids = values.topk(base.TOP)
        vals = logits.cpu().numpy().astype(float)
        tokens = ids.tolist()
        if not np.isfinite(vals).all():
            raise ValueError('Non-finite scores')
        prob = softmax(vals)
        self.entropy -= float(prob @ np.log(np.maximum(prob, 1.e-300)))
        token = self.writer.draw(prob, tokens, prefix) if self.local else self.writer.draw(prob, tokens)
        self.seconds += time.perf_counter()-start
        return int(token)

    def forward_done(self, device):
        self.forwards += 1
        base.sync(device)


def generate(net, row, arm, i, classes, *, limit=LIMIT, warm=False):
    key, seed = KEYS[i % len(KEYS)], 40001 if warm else 97700+i
    kind, bits, payload = parameters(arm, i)
    initial = base.prompt(net.tokenizer, row, SYSTEM)
    width = prompt_width(initial, limit, net.model.config.max_position_embeddings)
    common = dict(bits=bits, payload=payload, kind=kind, block_width=width)
    if kind == 'plain':
        control = base.generate(net, row, 'plain', seed, None, key, limit=limit, system=SYSTEM)
        return dict(control, **common, off_prefix=None, no_neighbor=None)
    channel = WalshLocal if kind == 'local' else WalshClock
    field = channel(classes[kind], secret(key), bits=bits, message=payload)
    trial = Trial(field, seed)
    base.sync(net.device)
    start = time.perf_counter()
    ids = (base.ar if net.family == 'ar' else base.fast)(net, initial, trial, limit)
    base.sync(net.device)
    seconds = time.perf_counter()-start
    text = net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids) < limit:
        raise ValueError('Encoding error')
    display = text.rstrip('\ufffd')
    actual = trial.writer.counts
    canonical = field.classes.histogram(display)
    if canonical != field.classes.histogram(lexical_text(display).upper().replace(' ', '   ')):
        raise AssertionError('Lexical retyping mismatch')
    return dict(model=net.family, source=row['source'], arm=arm, key=key, seed=seed,
                seconds=seconds, sampler=trial.seconds, forwards=trial.forwards,
                decisions=trial.decisions, unavailable=trial.off_prefix if trial.local else 0,
                no_neighbor=trial.no_neighbor, off_prefix=trial.off_prefix,
                entropy=trial.entropy/max(trial.decisions, 1),
                raced=actual.total(), aligned=(actual & canonical).total(),
                prompt_tokens=len(initial), tokens=len(ids), capped=len(ids) == limit,
                incomplete_utf8=display != text, ids=ids, text=display, **common)


def run(data, models, out, device):
    import transformers
    from research.qwen.q2 import fetch
    if hashlib.sha256(data.read_bytes()).hexdigest() != FROZEN:
        raise ValueError('Different input')
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if len(rows) != 6 or len({r['source'] for r in rows}) != len(rows):
        raise ValueError('Expected six different questions')
    out.mkdir(exist_ok=True, parents=True)
    cuda = device.startswith('cuda')
    metadata = dict(data=FROZEN, python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, numpy=np.__version__, temp=base.TEMP,
                    limit=LIMIT, top=base.TOP, threshold=base.THRESHOLD, subblock=base.SUBBLOCK,
                    system=SYSTEM, keys=KEYS, arms=ARMS,
                    gpu=torch.cuda.get_device_name(device) if cuda else None, models={})
    torch.manual_seed(97700)
    for family, name in MODELS.items():
        net = Qwen25.load(fetch(models, name), device=device)
        if net.family != family:
            raise ValueError('Model family mismatch')
        classes = {'clock': Classes(net.tokenizer), 'local': LocalClasses(net.tokenizer)}
        for arm in ARMS:
            # Warm-up checks serialization, but never becomes part of the pilot.
            json.dumps(generate(net, base.WARMUP, arm, 0, classes, limit=8, warm=True), allow_nan=False)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        count = 0
        with (out / (family+'.jsonl')).open('x') as stream:
            for i, row in enumerate(rows):
                for arm in np.random.default_rng([55101, i]).permutation(ARMS).tolist():
                    record = generate(net, row, arm, i, classes)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                    stream.flush()
                    count += 1
                metadata['models'][family] = dict(name=name, n=count,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)
                (out/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
                print(family, i+1, 'of', len(rows), 'completed', count, 'answers', flush=True)
        del net, classes
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'models', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', default='cuda')
    run(**vars(parser.parse_args()))
