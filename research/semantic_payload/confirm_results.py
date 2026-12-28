"""Fresh-law and repeated-key outcomes for a 16-bit A-only confirmation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .aliases import book, conditional_rs, expected, fast_board, scan
from .alias_edit import digest
from .alias_extract import compare
from .alias_prepare import Memo
from .alias_report import aggregate_expected, aggregate_fixed, LEVELS
from .channel import Outcome
from .confirm_edit import releases
from .confirm_prepare import dump, external_ids, labels, N, PER_KEY, SEEDS
from .reader import costs, Evidence


def encode(folder, model, peer):
    begin = time.process_time()
    table = json.loads((folder/'frozen.json').read_text())
    if [g['message'] for g in table['cases']] != labels() or table['peer'] != external_ids():
        raise ValueError('assignments changed')
    actual = json.loads((folder/'edited.json').read_text())
    if {k:v['A'] for k,v in actual.items()} != releases(table):
        raise ValueError('rewritten originals changed')
    responses = json.loads(peer.read_text())
    if [x['id'] for x in responses] != list(range(12)):
        raise ValueError('peer output incomplete')
    independent = {}
    for case, response in zip(table['peer'], responses, strict=True):
        key = f"{case}-{table['cases'][case]['slot']}"
        actual[key]['EXT'] = response['text']
        independent[case] = compare(actual[key]['A'], response['text'])
    memo = Memo(MiniLM(model))
    reader = Evidence(memo)
    original = np.load(folder/'author.npz')
    precomputed = {k:original[k] for k in ('semantic','lex')}
    cost = {}
    valid = {}
    for count,(key, item) in enumerate(actual.items()):
        i,j = map(int,key.split('-'))
        for mode, text in item.items():
            observation = None if mode == 'A' else reader.read(text)
            valid[key+'/'+mode] = observation is None or observation['valid']
            for feature in ('semantic','lex'):
                x = precomputed[feature][i,j] if observation is None else costs(observation[feature])
                cost[key+'/'+mode+'/'+feature] = x
        if count % 16 == 15:
            print('input', count+1, 'CPU', round(time.process_time()-begin, 1), flush=True)
    np.savez(folder/'scores.npz', **cost)
    meta = dict(cache=memo.encode.cache_info()._asdict(), independent=independent,
                valid=valid, cpu_s=time.process_time()-begin, peer=digest(peer),
                frozen=digest(folder/'frozen.json'), edited=digest(folder/'edited.json'))
    dump(folder/'costs.json', meta)


def measure(grid, table, i, message, valid):
    hit = scan(grid, table)
    out = dict(seed=SEEDS[i//PER_KEY], case=i, p=hit.pvalue, valid=valid,
               right=valid and hit.message == message, ber=(message^hit.message).bit_count()/16.)
    if table.independent:
        out['analytic'] = {str(a):asdict(expected(grid, 16, a, table.own(message))
                                          if valid else Outcome(0.,0.,1.)) for a in LEVELS}
    return out


def statistics(records):
    out = {}
    for name, rows in records.items():
        fixed = {str(a):aggregate_fixed(rows,a) for a in LEVELS}
        for a in LEVELS:
            by_seed = {}
            for seed in SEEDS:
                items = [r for r in rows if r['seed'] == seed]
                by_seed[seed] = aggregate_fixed(items,a)
            fixed[str(a)]['keys'] = by_seed
        out[name] = dict(observed=fixed)
        if 'analytic' in rows[0]:
            out[name]['expected'] = {str(a):aggregate_expected(rows,a) for a in LEVELS}
    return out


def evaluate(folder, dest):
    start = time.process_time()
    table = json.loads((folder/'frozen.json').read_text())
    meta = json.loads((folder/'costs.json').read_text())
    if meta['frozen'] != digest(folder/'frozen.json') or meta['edited'] != digest(folder/'edited.json'):
        raise ValueError('stale extraction')
    with np.load(folder/'scores.npz') as data:
        boards = {k:fast_board(data[k]) for k in data.files}
    records = {}
    for i, group in enumerate(table['cases']):
        if group['seed'] != SEEDS[i//PER_KEY]:
            raise ValueError('wrong repeated key')
        m = group['message']
        for policy, layers in (('One',1),('A8',8)):
            j = group['slot'] if layers == 8 else 0
            key = f'{i}-{j}'
            current = book(group['seed'],16,layers)
            shifted = conditional_rs(16, m, current.own(m), np.random.default_rng([221882,i,layers]))
            views = ['A','PAWS']
            if i in table['peer'] and layers == 8:
                views.append('EXT')
            for mode in views:
                valid = meta['valid'][key+'/'+mode]
                variants = (('',current,'semantic'), ('_rs',shifted,'semantic'), ('_lex',current,'lex'))
                for suffix, use, feature in variants:
                    grid = boards[key+'/'+mode+'/'+feature]
                    result = measure(grid, use, i, m, valid)
                    label = f'{policy}{suffix}/{mode}'
                    records.setdefault(label,[]).append(result)
                    if i in table['peer'] and layers == 8 and mode in ('A','PAWS'):
                        records.setdefault(label+'_subset',[]).append(result)
        if i % 16 == 15:
            print('read',i+1, 'CPU',round(time.process_time()-start,1), flush=True)
    results = statistics(records)
    pair, values = {}, {}
    idx = np.random.default_rng(221884).integers(N,size=(10000,N))
    for mode in ('A','PAWS'):
        a, b = [records[f'{method}/{mode}'] for method in ('A8','One')]
        for method, block in (('A8',a),('One',b)):
            values[f'{method}/{mode}'] = [x['analytic']['0.01']['correct'] for x in block]
        delta = np.asarray(values['A8/'+mode])-values['One/'+mode]
        low, high = np.quantile(delta[idx].mean(axis=1), [.025,.975])
        hits = lambda g: np.array([x['p'] <= .01 and x['right'] for x in g])
        win, lose = int((hits(a)&~hits(b)).sum()), int((hits(b)&~hits(a)).sum())
        pair[mode] = dict(mean=float(delta.mean()), lo=float(low), hi=float(high),
                          observed_wins=win, observed_losses=lose)
    correct = lambda name:results[name]['observed']['0.01']['correct']
    gate = dict(source=correct('A8/A') >= .90*N, rewrite=correct('A8/PAWS') >= .80*N,
                improvement=correct('A8/PAWS')-correct('One/PAWS') >= .15*N,
                bootstrap=pair['PAWS']['lo'] > 0., external=correct('A8/EXT') >= 8)
    report = dict(protocol=table['protocol'], seeds=SEEDS, source=meta['frozen'],
                  outcomes=results, paired=pair, analytic=values, thresholds=gate,
                  prepare=json.loads((folder/'timing.json').read_text()),
                  edit=json.loads((folder/'edit_meta.json').read_text()),
                  extraction={k:v for k,v in meta.items() if k != 'valid'},
                  cpu_s=time.process_time()-start)
    dump(dest, report)
    dump(folder/'records.json', records)
    print(gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','model','peer','dest'):
        parser.add_argument(name, type=Path)
    opt = parser.parse_args()
    encode(opt.folder, opt.model, opt.peer)
    evaluate(opt.folder, opt.dest)
