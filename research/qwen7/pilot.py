"""Fixed R2-7 trial, 60 ordinary answers. No reranking or rejection sampling."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import signal
import time

import numpy as np
import torch
import transformers

from research.clock_race import paired as clocks
from research.qwen7.split import MODELS, cache_check, load, statistics
from research.walsh_clock import r2s
from wassermark.clock_race import Classes
from wassermark.walsh_local import LocalClasses

ARMS = ('plain', 'local', 'local8', 'local16', 'clockmark')
LIMIT = 512


def deadline(*args):
    raise RuntimeError('R2-7 exceeded the 90-minute budget')


def save(path, data):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def input_rows(data):
    if hashlib.sha256(data.read_bytes()).hexdigest() != r2s.FROZEN:
        raise ValueError('Different R2 inputs')
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if len(rows) != 6 or len({r['source'] for r in rows}) != 6:
        raise ValueError('Different R2 question count')
    return rows


def sample(net, row, arm, i, classes, *, limit=LIMIT, warm=False):
    key, seed = r2s.KEYS[i%3], 40001 if warm else 97700+i
    if arm not in ARMS:
        raise ValueError('Undeclared profile')
    if arm in ('local8', 'local16'):
        record = r2s.generate(net, row, arm, i, classes, limit=limit, warm=warm)
    else:
        if arm == 'clockmark':
            tape = classes['clock'], r2s.secret(key)
            record = clocks.generate(net, row, arm, seed, tape, None, key=key, limit=limit,
                                     system=r2s.SYSTEM)
        else:
            record = r2s.base.generate(net, row, arm, seed, None, key, limit=limit, system=r2s.SYSTEM)
        record.update(bits=0, kind=arm, payload=None,
                      block_width=(record['prompt_tokens']+limit+31)//32*32)
    record.update(instruction='long', scale='7B')
    if (record['tokens'] != len(record['ids']) or record['model'] != net.family or record['key'] != key
            or record['seed'] != seed or record['source'] != row['source'] or record['arm'] != arm
            or record['capped'] != (record['tokens'] == limit)
            or record['text'] != net.tokenizer.decode(record['ids']).strip().rstrip('\ufffd')
            or record['block_width'] > net.model.config.max_position_embeddings):
        raise ValueError('Inconsistent 7B record')
    return record


def one_model(temp, out, rows, devices, family, meta, start):
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    net, bridge, details = load(temp, family, devices)
    meta['models'][family] = details
    save(out/'run.json', meta)
    initial = r2s.base.prompt(net.tokenizer, r2s.base.WARMUP, r2s.SYSTEM)
    if len(initial) < 64:
        raise ValueError('Short cache test prompt')
    details['cache'] = cache_check(net, initial[:64], devices)
    prompts = [r2s.base.prompt(net.tokenizer, row, r2s.SYSTEM) for row in rows]
    if list(map(len, prompts)) != [541, 430, 413, 692, 518, 430]:
        raise ValueError('Changed prompt IDs')
    widths = [r2s.prompt_width(x, LIMIT, net.model.config.max_position_embeddings) for x in prompts]
    if max(widths) != 1216:
        raise ValueError('Incorrect padded context')
    details['widths'] = widths
    classes = {'clock':Classes(net.tokenizer), 'local':LocalClasses(net.tokenizer)}
    before = time.perf_counter()
    for arm in ARMS:
        json.dumps(sample(net, r2s.base.WARMUP, arm, 0, classes, limit=8, warm=True), allow_nan=False)
    details.update(warm_s=time.perf_counter()-before, warm_devices=statistics(devices))
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    initial_forwards = bridge.calls
    total_calls = count = 0
    with (out / (family+'.jsonl')).open('x') as stream:
        for i, row in enumerate(rows):
            for arm in np.random.default_rng([77221, i]).permutation(ARMS).tolist():
                record = sample(net, row, arm, i, classes)
                count += 1
                total_calls += record['forwards']
                if bridge.calls != initial_forwards + total_calls:
                    raise RuntimeError('Unexpected number of transfers')
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                details.update(n=count, devices=statistics(devices), forwards=total_calls,
                               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                meta['elapsed_s'] = time.perf_counter()-start
                save(out/'run.json', meta)
                print(family, count, 'of 30', round(meta['elapsed_s'], 1), flush=True)


def run(data, temp, out):
    if transformers.__version__ != '4.57.6' or torch.cuda.device_count() < 2:
        raise RuntimeError('Requires Transformers 4.57.6 and two GPUs')
    start = time.perf_counter()
    rows = input_rows(data)
    devices = [torch.device('cuda:0'), torch.device('cuda:1')]
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(data=r2s.FROZEN, system=r2s.SYSTEM, arms=ARMS, keys=r2s.KEYS, device='cuda',
                python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                numpy=np.__version__, temp=r2s.base.TEMP, top=r2s.base.TOP, limit=LIMIT,
                threshold=r2s.base.THRESHOLD, subblock=r2s.base.SUBBLOCK, dtype='float16',
                initial=statistics(devices), models={})
    save(out/'run.json', meta)
    torch.manual_seed(97700)
    for family in MODELS:
        one_model(temp, out, rows, devices, family, meta, start)
        gc.collect()
        for device in devices:
            torch.cuda.synchronize(device)
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        cleared = statistics(devices)
        meta['models'][family]['cleared'] = cleared
        save(out/'run.json', meta)
        if max(x['allocated'] for x in cleared) > 2**30:
            raise RuntimeError('Large live tensors after releasing the model')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'temp', 'out'):
        parser.add_argument(name, type=Path)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(90*60)
    run(**vars(parser.parse_args()))
