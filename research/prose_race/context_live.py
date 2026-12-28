"""One real P8d run per Fast prompt, plus two presence-only integration checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.special import gammaincc
import torch

from research.prose_race.fast import (LIMIT, ROOT, THRESHOLD, memory, no_cancel, no_progress,
                                      run, snapshot)
from wassermark.live_diffusion import LiveDiffusion, _load, _prompt
from wassermark.local_race import LocalRace
from wassermark.projected_fast import PrefixChoice
from wassermark.wordcode import MIN_WORDS, lexical_text


def presence(net, out):
    prompts = json.loads((ROOT/'prompts.json').read_text())
    key = np.random.default_rng([8, 2028]).bytes(32)
    reader = LocalRace(net.tokenizer, key)
    rows = []
    for i in (1, 3):
        path = out/f'{i:02}-presence.json'
        seed = 10500+i
        if path.exists():
            row = json.loads(path.read_text())
            if row['index'] != i or row['seed'] != seed or row['local_version'] != reader.version:
                raise ValueError('Previous run has different settings')
        else:
            start, c = time.monotonic(), time.process_time()
            prompt, prefix = _prompt(net.tokenizer, [dict(role='user', content=prompts[i])],
                                     False, prose=True)
            choice = PrefixChoice(reader, None, seed)
            text = LiveDiffusion._sample(SimpleNamespace(net=net), prompt, prefix, LIMIT, seed,
                                         no_progress, no_cancel, threshold=THRESHOLD, choice=choice)
            cpu, wall = time.process_time()-c, time.monotonic()-start
            detected = reader.detect(text)
            if detected != reader.detect(lexical_text(text)) or not text:
                raise ValueError('Invalid visible answer')
            p = (float(gammaincc(detected['units'], detected['s1']))
                 if detected['count'] >= MIN_WORDS else 1.)
            row = dict(index=i, seed=seed, public_key_number=2028, local_version=reader.version,
                       mode='presence', text=text, units=detected['units'], count=detected['count'],
                       p=p, cpu=cpu, wall=wall, races=len(choice.used), peak_kib=memory())
            snapshot(path, row)
        rows.append(row)
        print(path.name, row['units'], row['races'], round(row['wall'], 2), round(row['p'], 6),
              flush=True)
    other = [json.loads((out/f'{i:02}-marked.json').read_text()) for i in range(1, 12, 2)]
    combined = other+rows
    order = np.random.default_rng(74472).permutation(len(combined))
    review = [dict(trial=j, prompt=prompts[combined[q]['index']], text=combined[q]['text'])
              for j, q in enumerate(order)]
    path = out/'blind_all.json'
    snapshot(path, review)
    snapshot(out/'presence.json', dict(rows=[{k: v for k, v in row.items() if k != 'text'}
                                               for row in rows],
         blind_all_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--trace', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    start = time.monotonic()
    net = _load(args.models/'Fast_dLLM_v2_1.5B')
    elapsed = time.monotonic()-start
    print('loaded', round(elapsed, 2), memory(), flush=True)
    run(net, args.out, load_seconds=elapsed, modes=('marked',), local=True,
        trace_directory=args.trace)
    presence(net, args.out)
