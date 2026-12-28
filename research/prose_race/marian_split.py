"""Segment-wise Marian translation, a single local address stream across the answer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.special import softmax
from tokenizers import Tokenizer
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from research.diffusion.align import digest
from research.prose_race.context_pilot import THRESHOLD
from research.prose_race.fast import snapshot
from research.prose_token.fit import TOKENIZER
from wassermark.live_diffusion import _translator
from wassermark.local_race import LocalRace
from wassermark.projected_race import compete, weighted_choice
from wassermark.wordcode import lexical_text, words

MODES = ('greedy', 'plain', 'local', 'cool_plain', 'cool_local')
LIMIT = 96


def segments(text):
    return [v for v in re.split(r'(?<=[.!?])\s+', text.strip()) if v]


class Stream(LogitsProcessor):
    def __init__(self, tokenizer, reader, mode, bit, seed):
        self.tok, self.reader, self.bit = tokenizer, reader, bit
        self.cool, self.marked = mode.startswith('cool'), mode.endswith('local')
        self.used, self.winners = set(), {}
        self.special = frozenset(tokenizer.all_special_ids)
        self.rng = np.random.default_rng(seed)
        self.set_segment('', 1)

    def set_segment(self, prefix, source_length):
        self.prefix = prefix+' ' if prefix else ''
        self.min_target = max(1, source_length//2)
        self.blocked = 0

    def fragment(self, head):
        return self.tok.decode(head, skip_special_tokens=True)

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 1:
            raise ValueError('One segment at a time')
        ids = input_ids[0].tolist()
        fragment = self.fragment(ids)
        values = scores[0].clone()
        if self.cool and len(ids)-1 < self.min_target and len(words(fragment)) < 2:
            eos = self.tok.eos_token_id
            if int(eos) in values.topk(8).indices.tolist() and torch.isfinite(values[eos]):
                self.blocked += 1
            values[eos] = -torch.inf
        val, idx = values.topk(8 if self.cool else 32)
        if not torch.isfinite(val[0]):
            raise ValueError('No valid continuation')
        p = softmax(val.cpu().numpy().astype(float)/(.50 if self.cool else .68))
        candidates = idx.tolist()
        if self.marked:
            # One running ID sequence, independent of sentence boundaries.
            base = self.reader.ids(self.prefix+fragment)
            n = len(base)
            codes = []
            for j, candidate in enumerate(candidates):
                if candidate in self.special or p[j] < 1.e-10:
                    codes.append(None)
                    continue
                new = self.reader.ids(self.prefix+self.fragment(ids+[candidate]))
                codes.append(new[n] if len(new) > n and new[:n] == base else None)
            tag = self.reader.address(base)
            j, win = compete(p, codes, tag, self.bit, self.reader, self.used, self.rng)
            if win is not None:
                self.winners[tag] = win
        else:
            j = weighted_choice(p, self.rng)
        out = torch.full_like(scores, -torch.inf)
        out[0, candidates[j]] = 0
        return out


@torch.inference_mode()
def translate(mt, reader, draft, mode):
    i, bit = draft['index'], draft['bit']
    control = Stream(mt.tokenizer, reader, mode, bit, 10600+i)
    opts = {} if mode == 'greedy' else dict(logits_processor=LogitsProcessorList([control]))
    outputs, details = [], []
    start, c = time.monotonic(), time.process_time()
    for part in segments(draft['text']):
        x = mt.tokenizer([part], return_tensors='pt')
        n = int(x.input_ids.size(1))
        if n > 256:
            raise ValueError('Segment would be truncated')
        control.set_segment(' '.join(outputs), n)
        ids = mt.net.generate(**x, **opts, do_sample=False, num_beams=1, max_new_tokens=LIMIT)
        target = ids[0, 1:].tolist()
        decoded = mt.tokenizer.decode(target, skip_special_tokens=True).strip()
        outputs.append(decoded)
        details.append(dict(source=n, target=len(target), present=bool(lexical_text(decoded)),
                            eos=bool(target and target[-1] == mt.tokenizer.eos_token_id),
                            at_limit=len(target) >= LIMIT, blocked=control.blocked))
    text = ' '.join(outputs)
    result = dict(mode=mode, index=i, bit=bit, seed=10600+i,
                  wall=time.monotonic()-start, cpu=time.process_time()-c, segments=details,
                  input_fragments=len(details), present_fragments=sum(r['present'] for r in details),
                  output_fragments=len(segments(text)), eos=sum(r['eos'] for r in details),
                  at_limit=sum(r['at_limit'] for r in details),
                  blocked=sum(r['blocked'] for r in details),
                  races=len(control.winners), retained=reader.matches(reader.ids(text), control.winners),
                  sha256=hashlib.sha256(text.encode()).hexdigest())
    if set(control.winners) != control.used:
        raise ValueError('Incomplete winner audit')
    typed = lexical_text(text)
    score = reader.detect(text)
    if score != reader.detect(typed.upper().replace(' ', ' ,!   ')):
        raise ValueError('Retyping failed')
    snip = typed.split()
    if snip:
        snip.pop(int(np.random.default_rng(74701+i).integers(len(snip))))
    for view, measurement in [('base', score), ('delete', reader.detect(' '.join(snip)))]:
        result[view] = dict(**measurement,
                            success=measurement['guess'] == bit and measurement['p'] <= .01,
                            app=measurement['guess'] == bit and measurement['p'] <= THRESHOLD)
    return result, dict(source=draft['text'], translated=text)


def run(args):
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError('Wrong tokenizer')
    args.out.mkdir(exist_ok=True, parents=True)
    reader = LocalRace(Tokenizer.from_file(str(args.tokenizer)),
                       np.random.default_rng([8, 2077]).bytes(32))
    mt = _translator(args.model)
    rows, anonymous = [], []
    for i in (1, 3):
        data = json.loads((args.fast/f'{i:02}-marked.json').read_text())
        for mode in MODES:
            record, example = translate(mt, reader, data, mode)
            rows.append(record)
            anonymous.append(example)
            print(len(rows), 'of', len(MODES)*2, flush=True)
    order = np.random.default_rng(74474).permutation(len(anonymous))
    snapshot(args.out/'blind.json', [dict(trial=j, **anonymous[r]) for j, r in enumerate(order)])
    snapshot(args.out/'measurements.json', dict(rows=rows, tokenizer_sha256=TOKENIZER,
             model_sha256=digest(args.model/'pytorch_model.bin'),
             blind_sha256=digest(args.out/'blind.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fast', 'model', 'tokenizer', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args)
