"""Frozen two-question Fast-dLLM engineering comparison, not a population test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from research.prose_race.fast import ROOT, PROMPTS, FastRace, ProjectedRace, _load, memory, snapshot


def run(net, out):
    file = ROOT/'prompts.json'
    if hashlib.sha256(file.read_bytes()).hexdigest() != PROMPTS:
        raise ValueError("Unexpected prompts")
    prompts = json.loads(file.read_text())
    out.mkdir(exist_ok=True, parents=True)
    key = np.random.default_rng([8, 2027]).bytes(32)
    adapter = FastRace(net, ProjectedRace(net.tokenizer, key))
    results = []
    for i in (1, 3):
        file = out/f'{i:02}-left.json'
        if file.exists():
            row = json.loads(file.read_text())
        else:
            start, c = time.monotonic(), time.process_time()
            result = adapter.sample([dict(role='user', content=prompts[i])],
                                    mode='marked', bit=1-i//2, seed=10500+i,
                                    left_only=True, max_temperature=.8)
            row = dict(index=i, bit=1-i//2, seed=10500+i, **result,
                       wall=time.monotonic()-start, cpu=time.process_time()-c, peak_kib=memory())
            snapshot(file, row)
        print(i, row['n_tokens'], row['calls'], row['races'], row['retained'],
              round(row['wall'], 2), round(row['p'], 6), int(row['matched']), flush=True)
        results.append({k: v for k, v in row.items() if k != 'text'})
    snapshot(out/'measurements.json', dict(public_key_number=2027, left_only=True, max_temperature=.8,
                                         prompts_sha256=PROMPTS, rows=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(_load(args.models/'Fast_dLLM_v2_1.5B'), args.out)
