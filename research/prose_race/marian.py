"""Measure EN→RU controlled decoding on the same two public Fast drafts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from tokenizers import Tokenizer
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from research.diffusion.align import digest
from research.prose_race.context_pilot import THRESHOLD
from research.prose_race.fast import no_cancel, snapshot
from research.prose_token.fit import TOKENIZER
from wassermark.live_diffusion import _translator, _translate
from wassermark.local_race import LocalRace
from wassermark.projected_fast import PrefixChoice
from wassermark.projected_race import ProjectedRace, weighted_choice
from wassermark.wordcode import lexical_text


class Matched:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def translator(self, tokenizer):
        rng = self.rng

        class Plain(LogitsProcessor):
            def __call__(self, input_ids, scores):
                val, idx = scores[0].topk(32)
                p = softmax(val.cpu().numpy().astype(float)/.68)
                j = weighted_choice(p, rng)
                out = torch.full_like(scores, -torch.inf)
                out[0, idx[j]] = 0
                return out
        return LogitsProcessorList([Plain()])


class Watched(PrefixChoice):
    """The actual live controller chooses. The wrapper only observes the chosen row."""
    def translator(self, tokenizer):
        inner = super().translator(tokenizer)
        owner = self
        self.winners = {}

        class Watch(LogitsProcessor):
            def __call__(self, input_ids, scores):
                before = owner.used.copy()
                out = inner(input_ids, scores)
                if added := owner.used-before:
                    tag, = added
                    head = input_ids[0].tolist()
                    final = head+[int(out[0].argmax())]
                    orig = owner.race.ids(tokenizer.decode(head, skip_special_tokens=True))
                    next_ids = owner.race.ids(tokenizer.decode(final, skip_special_tokens=True))
                    if tag != owner.race.address(orig) or next_ids[:len(orig)] != orig:
                        raise ValueError('Wrong row in live translator')
                    owner.winners[tag] = next_ids[len(orig)]
                return out
        return LogitsProcessorList([Watch()])


def run(args):
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError('Wrong tokenizer')
    args.out.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(str(args.tokenizer))
    key = np.random.default_rng([8, 2077]).bytes(32)
    readers = dict(position=ProjectedRace(tok, key), local=LocalRace(tok, key))
    mt = _translator(args.model)
    entries, anonymous = [], []
    for i in (1, 3):
        data = json.loads((args.fast/f'{i:02}-marked.json').read_text())
        text, bit = data['text'], data['bit']
        source_length = len(mt.tokenizer([text]).input_ids[0])
        seed = 10600+i
        for mode in ('greedy', 'plain', *readers):
            reader = readers.get(mode)
            choice = Watched(reader, bit, seed) if reader else Matched(seed) if mode == 'plain' else None
            start, c = time.monotonic(), time.process_time()
            out = _translate(mt, [text], no_cancel, 416, choice=choice)[0]
            raw_time, wall = time.process_time()-c, time.monotonic()-start
            if not out:
                raise ValueError('Empty translation')
            row = dict(index=i, bit=bit, seed=seed, mode=mode, source_tokens=source_length,
                       target_tokens=len(mt.tokenizer(text_target=[out]).input_ids[0]),
                       sha256=hashlib.sha256(out.encode()).hexdigest(), seconds=wall, cpu=raw_time)
            if reader is not None:
                if set(choice.winners) != choice.used:
                    raise ValueError('Lost recorded event')
                row.update(races=len(choice.used),
                           retained=reader.matches(reader.ids(out), choice.winners))
            for name, detector in readers.items():
                measured = detector.detect(out)
                if measured != detector.detect(lexical_text(out)):
                    raise ValueError('Retyping failed')
                row[name] = dict(**measured,
                                 success=measured['guess'] == bit and measured['p'] <= .01,
                                 app=measured['guess'] == bit and measured['p'] <= THRESHOLD)
            entries.append(row)
            anonymous.append(dict(source=text, translated=out))
            print(i, mode, source_length, row['target_tokens'], round(wall, 3), flush=True)
    order = np.random.default_rng(74473).permutation(len(anonymous))
    snapshot(args.out/'blind.json', [dict(trial=j, **anonymous[r]) for j, r in enumerate(order)])
    snapshot(args.out/'measurements.json', dict(rows=entries, tokenizer_sha256=TOKENIZER,
             model_sha256=digest(args.model/'pytorch_model.bin'),
             blind_sha256=digest(args.out/'blind.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fast', 'model', 'tokenizer', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args)
