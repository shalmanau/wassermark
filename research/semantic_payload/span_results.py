"""One fixed read per held-out response and method. Repeated text reuses no window cache."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .aliases import fast_board
from .alias_edit import distance, words
from .alias_extract import compare
from .alias_prepare import SEEDS
from .books import conditional, decode, iid_probability
from .channel import ALPHAS, BITS, Outcome
from .span_data import partition
from .span_edit import MODES
from .span_reader import SpanReader, METHODS
from .span_screen import verify


def extract(root, model):
    verify(root)
    start = time.process_time()
    input_data = json.loads((root/'edited.json').read_text())
    parts, _ = partition(root)
    reader = SpanReader(MiniLM(model), parts['train'])
    ready = time.process_time()
    cache = root/'costs'
    cache.mkdir(exist_ok=True)
    records = []
    for i, row in enumerate(input_data['rows']):
        info = {}
        for mode in MODES:
            text = row[mode]
            path = cache/f'{i}-{mode}.json'
            checksum = hashlib.sha256(text.encode()).hexdigest()
            if path.exists():
                result = json.loads(path.read_text())
                if result['sha256'] != checksum:
                    raise ValueError('input changed after costing')
            else:
                boards, timing = reader.read(text)
                result = dict(sha256=checksum, timing=timing,
                              costs={name: grid.costs.tolist() if grid is not None else None
                                     for name, grid in boards.items()})
                path.write_text(json.dumps(result, allow_nan=False)+'\n')
            info[mode] = result
        print('held-out prompt', i+1, 'CPU', round(time.process_time()-start,1), flush=True)
        records.append(info)
    return dict(setup_s=ready-start, cpu_s=time.process_time()-start, rows=records), input_data


def evaluate(tables, dataset):
    samples = []
    elapsed = {}
    detail = {}
    for i, row in enumerate(dataset['rows']):
        target = row['plan']
        full = {v: {name: fast_board(cost) if cost is not None else None
                    for name, cost in item['costs'].items()}
                for v, item in tables['rows'][i].items()}
        sample = {}
        for bits in BITS:
            trials = [conditional(bits, seed, 221810+i, target) for seed in SEEDS]
            for view in MODES:
                for method in (*METHODS, 'RS-soft'):
                    b = full[view]['Span' if method == 'RS-soft' else method]
                    code = 'rs_soft' if method == 'RS-soft' else 'soft'
                    before = time.process_time()
                    data = []
                    for actual, candidates in trials:
                        j, p = decode(b, candidates[code], code) if b else (None, 1.)
                        data.append(dict(hit=j == actual, p=p, valid=j is not None,
                                         ber=(j ^ actual).bit_count()/bits if j is not None else None))
                    elapsed.setdefault(bits, []).append((time.process_time()-before)/len(trials))
                    item = dict(trials=data)
                    if method != 'RS-soft':
                        item['expected'] = {str(a): vars(iid_probability(b, bits, a, target)
                                                 if b else Outcome(0.,0.,1.)) for a in (*ALPHAS,1.)}
                    sample[f'{bits}/{view}/{method}'] = item
        samples.append(sample)
        for v in MODES:
            quality = compare(row['Clean'], row[v])
            origin = row['query']
            paired = row.get({'Sibling':'sibling_query', 'PAWS':'edited_query'}.get(v))
            diag = dict(words=quality['words'], change=quality['change'])
            if paired is not None:
                changes = [compare(a, b) for a,b in zip(origin, paired, strict=True)]
                diag.update(neg_changed=sum(t['neg_change'] for t in changes),
                            unchanged=sum(t['change'] == 0. for t in changes),
                            query_change=sum(distance(words(a), words(b)) for a,b in
                                             zip(origin, paired, strict=True))/
                                         sum(len(words(a)) for a in origin))
            detail.setdefault(v, []).append(diag)
    return samples, detail, {k:float(np.median(v))*1000 for k,v in elapsed.items()}


def fixed(rows, level):
    hit, error, ber = [], [], []
    for s in range(len(SEEDS)):
        accepted = [item['trials'][s] for item in rows
                    if item['trials'][s]['valid'] and item['trials'][s]['p'] <= level]
        hit.append(sum(r['hit'] for r in accepted))
        error.append(len(accepted)-hit[-1])
        ber.extend(r['ber'] for r in accepted)
    return dict(correct=hit, wrong=error,
                refuse=[len(rows)-h-e for h,e in zip(hit,error,strict=True)],
                ber_accepted=float(np.mean(ber)) if ber else None)


def aggregate(samples):
    report = {}
    per_case = {}
    for label in samples[0]:
        rows = [r[label] for r in samples]
        item = {}
        for a in (*ALPHAS,1.):
            key = str(a)
            state = dict(conditional_books=fixed(rows, a))
            if 'expected' in rows[0]:
                state['mean'] = {metric: float(np.mean([r['expected'][key][metric] for r in rows]))
                                 for metric in ('correct','wrong','refuse')}
                if a == .01:
                    per_case[label] = [r['expected'][key]['correct'] for r in rows]
            item[key] = state
        report[label] = item
    n = len(samples)
    boot = np.random.default_rng(221803).integers(n, size=(10000,n))
    effects = {}
    for b in BITS:
        for v in MODES:
            for other in ('Free','Max','Fast','Lex'):
                x = np.asarray(per_case[f'{b}/{v}/Span'])-per_case[f'{b}/{v}/{other}']
                lo, hi = np.quantile(x[boot].mean(axis=1), [.025,.975])
                effects[f'{b}/{v}/Span-{other}'] = dict(mean=float(x.mean()), lo=float(lo),hi=float(hi))
    return dict(n=n, summary=report, probabilities=per_case, paired_effects=effects)


def timing(tables):
    out = {}
    for v in MODES:
        numbers = [g[v]['timing'] for g in tables['rows']]
        summaries = {}
        for key in ('windows','distinct','fast_windows','full_s','free_s','fast_s','dp_s',
                    'total_s','tc','entropy','z','bound'):
            vals = [row[key] for row in numbers if key in row]
            if vals:
                summaries[key] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)),
                                      lo=float(np.min(vals)), hi=float(np.max(vals)))
        out[v] = summaries
    return out


def evaluate_gate(stats, performance):
    p = lambda v,k: stats['summary'][f'16/{v}/{k}']['0.01']['mean']['correct']
    channels = ('Clean','PAWS','DE')
    fast = all(performance[v]['fast_s']['mean']*2 <= performance[v]['full_s']['mean']
               and p(v,'Fast') >= p(v,'Span')-.05 for v in channels)
    return dict(
        transfer=all(p(v,'Span') >= threshold for v,threshold in
                     zip(channels,(.60,.35,.35),strict=True)),
        positioning=(p('DE','Span')-p('DE','Free') >= .05 and
                     all(p(v,'Span') >= p(v,'Free')-.05 for v in ('Clean','PAWS'))),
        fast=fast,
    )


def run(root, model, dest):
    start = time.process_time()
    tables, source = extract(root, model)
    samples, edit, search = evaluate(tables, source)
    stats = aggregate(samples)
    speed = timing(tables)
    visible = {k:v for k,v in source.items() if k != 'rows'}
    stats.update(visible, seeds=SEEDS, timings=speed, median_search_ms=search, changes=edit,
                 model_init_s=tables['setup_s'], encoder_s=tables['cpu_s'],
                 gate=evaluate_gate(stats,speed), cpu_s=time.process_time()-start)
    dest.write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(stats['gate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','model','dest'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
