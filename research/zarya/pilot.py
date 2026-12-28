"""Small fixed D3c feasibility study. Plain text, no marking or key material."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import torch
import transformers

from research.zarya.slots import slotted
from wassermark.zarya import SOURCES, Zarya, fetch

QUESTIONS = Path(__file__).parents[1]/'prose_race'/'prompts.json'
PROFILES = ('mdm', 'natural', 'ar', 'sequential', 'block', 'slots')


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def run_one(net, i, question, profile):
    seed = 63001+i
    limit = 32 if i == 2 else 64
    messages = [dict(role='user', content=question)]
    if profile == 'slots':
        result = slotted(net, messages, seed=seed, max_new_tokens=limit,
                         temperature=.7, slot_size=16, token_threshold=.30)
    else:
        result = net.generate(messages, mode='mdm' if profile == 'natural' else profile,
                              max_new_tokens=limit, seed=seed, steps=16, temperature=.7,
                              top_k=64, threshold=.90, block_size=8,
                              no_thinking=profile=='mdm', shuffle_prompt=profile=='mdm')
    tokens = result['ids']
    visible = [e for e in result['events'] if e['position'] < len(tokens)]
    if (len(visible) != len(tokens) or not result['eos'] and len(tokens) != limit
            or sorted(e['position'] for e in visible) != list(range(len(tokens)))
            or any(tokens[e['position']] != e['token'] for e in visible)):
        raise ValueError('Decoder returned an inconsistent trace')
    by_step = Counter(e['step'] for e in visible)
    tri = Counter(zip(tokens, tokens[1:], tokens[2:]))
    row = dict(index=i, seed=seed, mode=profile, text=result['text'], eos=result['eos'],
               length=len(tokens), computed=len(result['events']), calls=result['calls'],
               seconds=result['seconds'], repeat3=sum(v-1 for v in tri.values()),
               ready=sum(e['ready'] for e in visible),
               simultaneous=sum(n for n in by_step.values() if n > 1),
               additional=sum(n-1 for n in by_step.values()),
               specials=result.get('specials', 0))
    if profile == 'slots':
        row['from_initial_drafts'] = sum(e['initial'] for e in visible)
    return row, result


def run(models, out, name, profiles, device, offline):
    target = out/name
    target.mkdir(parents=True, exist_ok=True)
    stats = dict(name=name, revision=SOURCES[name]['revision'], profiles=profiles,
                 torch=torch.__version__, transformers=transformers.__version__,
                 python=platform.python_version(), device=device, threads=torch.get_num_threads(),
                 questions_sha256=hashlib.sha256(QUESTIONS.read_bytes()).hexdigest(), rows=[])
    if device == 'cuda':
        stats.update(gpu=torch.cuda.get_device_name(), dtype='float16')
        torch.cuda.reset_peak_memory_stats()
    else:
        stats['dtype'] = 'float32'
    save(target/'results.json', stats)
    start = time.perf_counter()
    folder = models/name if offline else fetch(models, name)
    stats['fetch_s'] = time.perf_counter()-start
    start = time.perf_counter()
    net = Zarya.load(folder, device=device)
    if device == 'cuda':
        torch.cuda.synchronize()
    stats['load_s'] = time.perf_counter()-start
    stats['parameters'] = sum(p.numel() for p in net.model.parameters())
    print(name, 'ready', stats['parameters'], round(stats['load_s'], 2), flush=True)
    save(target/'results.json', stats)
    for i, question in enumerate(json.loads(QUESTIONS.read_text())[:2]+['Hello!']):
        for profile in profiles:
            if i == 2 and profile not in ('block', 'slots'):
                continue
            row, result = run_one(net, i, question, profile)
            save(target/f'{i}-{profile}.json', result)
            if device == 'cuda':
                torch.cuda.synchronize()
                stats.update(peak_allocated=torch.cuda.max_memory_allocated(),
                             peak_reserved=torch.cuda.max_memory_reserved())
            stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            stats['rows'].append(row)
            save(target/'results.json', stats)
            print(name, i, profile, row['length'], row['calls'],
                  round(row['seconds'], 3), row['eos'], flush=True)


def main(args):
    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA device')
    failures = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        name = f'Zarya-{size}'
        try:
            run(args.models, args.out, name, args.profiles, args.device, args.offline)
        except Exception as error:
            if args.offline:
                raise
            # A network exception can refer to an expiring query URL.
            failures[name] = type(error).__name__
            print(name, 'failed', failures[name], flush=True)
            save(args.out/'failures.json', failures)
        finally:
            gc.collect()
            if args.device == 'cuda':
                torch.cuda.empty_cache()
    if failures:
        raise RuntimeError('One or more sizes failed, see partial results and failures.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sizes', nargs='+', choices=('0.6B', '1.7B', '4B'), required=True)
    p.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--offline', action='store_true')
    main(p.parse_args())
