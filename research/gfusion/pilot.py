"""Conditional D4 run on two T4s. Only public, verified data files are read."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path
import resource
import signal
import tempfile
import time

import requests
from safetensors import safe_open
import torch
import transformers

from research.gfusion.core import (BLOCK, EOS, MASK, SOURCES, decode, device_number,
                                   inspect_data, install)


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def download(folder, name):
    """Only the fixed manifest may be used. No credentials or model code."""
    if Path(name).name != name or name not in SOURCES['files']:
        raise ValueError('Not in the pinned manifest')
    if not name.endswith(('.safetensors', '.json', '.jinja')):
        raise ValueError('Not a data file')
    url = f"https://huggingface.co/{SOURCES['repo']}/resolve/{SOURCES['revision']}/{name}"
    path = folder / name
    for attempt in range(3):
        try:
            sha = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with path.open('wb') as fp:
                    for part in response.iter_content(chunk_size=2**20):
                        sha.update(part)
                        fp.write(part)
            if sha.hexdigest() != SOURCES['files'][name]:
                raise ValueError(f'Bad checksum on {name}')
            if name in SOURCES['bytes'] and path.stat().st_size != SOURCES['bytes'][name]:
                raise ValueError(f'Bad size on {name}')
            return path
        except requests.RequestException:
            if attempt == 2:
                raise RuntimeError(f'Unavailable file {name}') from None


def load_shard(path, names, expected, state, devices):
    with safe_open(path, framework='pt', device='cpu') as data:
        if names != set(data.keys()) or not set(state).isdisjoint(names):
            raise ValueError(f'Invalid index for {path.name}')
        for name in sorted(names):
            x = data.get_tensor(name)
            if x.dtype != torch.bfloat16 or x.shape != expected[name].shape:
                raise ValueError(f'Unexpected shape or precision for {name}')
            y = x.to(dtype=torch.float16, device=devices[device_number(name)])
            if not torch.isfinite(y).all():
                raise FloatingPointError(f'Nonfinite float16 weight {name}')
            state[name] = y


def device_stats(devices):
    return [dict(name=torch.cuda.get_device_name(d),
                 free=torch.cuda.mem_get_info(d)[0],
                 peak_allocated=torch.cuda.max_memory_allocated(d),
                 peak_reserved=torch.cuda.max_memory_reserved(d)) for d in devices]


def load_net(workspace, devices, stats, out):
    start = time.perf_counter()
    for name in SOURCES['files']:
        if not name.endswith('.safetensors'):
            download(workspace, name)
    net, weights, tok, prompts, shapes = inspect_data(workspace)
    stats.update(inspect_s=time.perf_counter() - start, shapes=shapes, shards=[])
    save(out/'run.json', stats)
    expected = net.state_dict()
    state = {}
    for shard in sorted(SOURCES['bytes']):
        start = time.perf_counter()
        # At most one shard on disk. No persistent state outside the job.
        with tempfile.TemporaryDirectory(dir=workspace) as temp:
            path = download(Path(temp), shard)
            download_s = time.perf_counter() - start
            start = time.perf_counter()
            names = {k for k, v in weights.items() if v == shard}
            load_shard(path, names, expected, state, devices)
        row = dict(name=shard, fetch_s=download_s, load_s=time.perf_counter()-start,
                   tensors=len(names), devices=device_stats(devices))
        stats['shards'].append(row)
        save(out/'run.json', stats)
        print(shard, len(names), round(download_s, 1), round(row['load_s'], 1), flush=True)
    net = install(net, state)
    return net, tok, prompts


def check_trace(result):
    ids, records = result['ids'], result['events']
    ordered, steps = {}, Counter()
    for e in records:
        i = e['position']
        if i < 0 or i in ordered or e['token'] == MASK:
            raise ValueError('Conflicting or masked output token')
        ordered[i] = e['token']
        steps[e['step']] += 1
    if (set(steps) != set(range(1, result['calls']+1))
            or [ordered.get(i) for i in range(len(ids))] != ids
            or result['eos'] and ordered.get(len(ids)) != EOS
            or not result['eos'] and len(ids) != 96
            or EOS in ids):
        raise ValueError('Inconsistent visible trace')


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    stats = dict(torch=torch.__version__, transformers=transformers.__version__,
                 revision=SOURCES['revision'], dtype='float16', block=BLOCK, gamma=.70,
                 temperature=0, limit=96, rows=[])
    save(args.out/'run.json', stats)
    if transformers.__version__ != '4.57.6':
        raise RuntimeError('Unexpected Transformers version')
    if torch.cuda.device_count() < 2:
        raise RuntimeError('Two GPUs required. No weights fetched.')
    devices = [torch.device('cuda:0'), torch.device('cuda:1')]
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    stats['initial'] = device_stats(devices)
    save(args.out/'run.json', stats)
    if min(d['free'] for d in stats['initial']) < 12*2**30:
        raise RuntimeError('Insufficient memory. No weights fetched.')
    args.temp.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.temp) as folder:
        net, tok, prompts = load_net(Path(folder), devices, stats, args.out)
    stats['ready_s'] = time.perf_counter() - started
    stats['loaded'] = device_stats(devices)
    save(args.out/'run.json', stats)
    for i, prompt in enumerate(prompts):
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        result = decode(net, prompt)
        check_trace(result)
        result['text'] = tok.decode(result['ids'], skip_special_tokens=True)
        save(args.out/f'{i}.json', result)
        ids = result['ids']
        kept = [e for e in result['events'] if e['position'] < len(ids)]
        counts = Counter(e['step'] for e in kept)
        row = dict(index=i, prompt_length=len(prompt), length=len(ids), eos=result['eos'],
                   seconds=result['seconds'], calls=result['calls'], prefill=result['prefill'],
                   commits=result['commits'], computed=len(result['events']),
                   ready=sum(e['ready'] for e in kept),
                   simultaneous=sum(n for n in counts.values() if n > 1),
                   specials=sum(t in {0, 1, EOS} or t >= 128000 for t in ids),
                   devices=device_stats(devices))
        stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats['rows'].append(row)
        stats['elapsed_s'] = time.perf_counter() - started
        save(args.out/'run.json', stats)
        print('D4', i, row['length'], row['calls'], row['ready'], row['eos'],
              round(row['seconds'], 1), flush=True)


def deadline(*unused):
    raise RuntimeError('D4 run exceeded its time budget')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--temp', required=True, type=Path)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(45*60)
    run(parser.parse_args())
