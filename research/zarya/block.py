"""D3b. Confidence-first masked slots without any next-token or verification logits."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import torch

from research.zarya.check import QUESTIONS
from wassermark.zarya import PAD, SOURCES, Zarya


def compare(net):
    reports, traces = [], []
    for cached in (True, False):
        trace = []
        def select(row, index, prefix):
            trace.append(row.float().clone())
            return int(row[:PAD].argmax())
        trial = net.generate([dict(role='user', content='Лёд?')], mode='block',
                             max_new_tokens=8, no_thinking=False, seed=715,
                             threshold=.90, use_cache=cached, pick=select)
        reports.append(trial['events'])
        traces.append(torch.stack(trace))
    if reports[0] != reports[1]:
        raise ValueError('Different choices with and without cache')
    error = float((traces[0]-traces[1]).abs().max())
    if not error <= .001:
        raise ValueError('Cache logit discrepancy')
    return dict(tokens=len(reports[0]), max_error=error, calls=trial['calls'])


def metrics(result):
    length = len(result['ids'])
    trigram = Counter(zip(result['ids'], result['ids'][1:], result['ids'][2:]))
    visible = [e for e in result['events'] if e['position'] < length]
    parallel = Counter(e['step'] for e in visible)
    return dict(text=result['text'], eos=result['eos'], length=length,
                computed=len(result['events']), calls=result['calls'], seconds=result['seconds'],
                repeat3=sum(v-1 for v in trigram.values()),
                ready=sum(e['ready'] for e in visible),
                simultaneous=sum(n for n in parallel.values() if n > 1),
                additional=sum(n-1 for n in parallel.values()))


def run(folder, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    net = Zarya.load(folder)
    stats = dict(name=folder.name, revision=SOURCES[folder.name]['revision'],
                 device='cpu', dtype='float32', threads=1, load_s=time.perf_counter()-start,
                 checks=compare(net), rows=[])
    print(stats, flush=True)
    for i, question in enumerate(QUESTIONS[:2]+['Hello!']):
        result = net.generate([dict(role='user', content=question)], mode='block',
                              max_new_tokens=32 if i == 2 else 64, seed=63001+i,
                              threshold=.90, block_size=8, no_thinking=False,
                              temperature=.7, top_k=64)
        (out/f'{i}-block.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        row = dict(index=i, seed=63001+i, mode='block', **metrics(result))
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
