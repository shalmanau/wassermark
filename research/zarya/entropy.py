"""D3d. Changing the mask order only, versus D3b."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import torch

from research.zarya.block import compare, metrics
from research.zarya.check import QUESTIONS
from wassermark.zarya import END, SOURCES, START, Zarya


class EntropyZarya(Zarya):
    gamma = .70

    @classmethod
    def confirm_block(cls, logits, threshold):
        # The confidence threshold belongs only to D3b.
        values = logits[:, :END+1].float().clone()
        if not torch.isfinite(values).all():
            raise FloatingPointError('Nonfinite decoder logits')
        values[:, START] = torch.finfo(values.dtype).min
        logp = values.log_softmax(-1)
        h = -(logp.exp()*logp).sum(-1)
        order = h.argsort()
        k = 1 + int((h[order[:-1]].double().cumsum(0) <= cls.gamma).sum())
        return sorted(order[:k].tolist())


def run(folder, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    net = EntropyZarya.load(folder)
    stats = dict(name=folder.name, revision=SOURCES[folder.name]['revision'],
                 device='cpu', dtype='float32', threads=1, gamma=net.gamma,
                 load_s=time.perf_counter()-start, checks=compare(net), rows=[])
    if stats['checks']['tokens'] != 8:
        raise ValueError('Unexpected test length')
    print(stats, flush=True)
    for i, question in enumerate(QUESTIONS[:2]):
        result = net.generate([dict(role='user', content=question)], mode='block',
                              max_new_tokens=64, seed=63001+i, block_size=8,
                              no_thinking=False, temperature=.7, top_k=64)
        (out/f'{i}-entropy.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        row = dict(index=i, seed=63001+i, mode='entropy', **metrics(result))
        print(row, flush=True)
        stats['rows'].append(row)
        stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (out/'results.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.models/'Zarya-0.6B', args.out)
