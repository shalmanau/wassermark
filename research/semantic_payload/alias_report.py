"""Fresh-law means and actual repeated-key decisions, explicitly separated."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from .aliases import book, conditional_rs, expected, fast_board, index, scan
from .alias_edit import digest
from .alias_prepare import SEEDS, tasks
from .channel import ALPHAS, BITS, Outcome
from .reader import costs


METHODS = ('One', 'Eight', 'A8', 'Pair8')
VIEWS = ('A', 'B', 'Light15', 'PAWS', 'DE')
NULL = ('A', 'B', 'EXT', 'RU', 'BACK', 'NULL')
LEVELS = (*ALPHAS, 1.)
RS_SEED = 221744


def mean(x):
    return float(np.mean(x)) if len(x) else None


def aggregate_fixed(flat, level):
    passed = [r for r in flat if r['valid'] and r['p'] <= level]
    correct = [r for r in passed if r['right']]
    errors = len(passed)-len(correct)
    return dict(n=len(flat), correct=len(correct), wrong=errors, refuse=len(flat)-len(passed),
                accepted_ber=mean([r['ber'] for r in passed]))


def aggregate_expected(flat, level):
    return {f: mean([r['analytic'][str(level)][f] for r in flat])
            for f in ('correct', 'wrong', 'refuse')}


def views_report(rows):
    report = {}
    for key in ('words', 'change', 'neg_change'):
        report[key] = mean([r[key] for r in rows])
    report.update(unchanged=sum(r['change'] == 0. for r in rows),
                  shortest=min(r['words'] for r in rows), longest=max(r['words'] for r in rows),
                  lost_rows=sum(bool(r['removed']) for r in rows))
    for k in ('learners', 'pair', 'random', 'test', 'day'):
        report[k] = dict(present=sum(k in r['present'] for r in rows),
                         lost=sum(k in r['removed'] for r in rows))
    return report


def decision(grid, table, i, message, bits, valid, times, *, speed=False):
    before = time.process_time()
    hit = scan(grid, table)
    if speed:
        times['scan'].append(time.process_time()-before)
        before = time.process_time()
        tree = index(SEEDS[i//8], bits)
        times['build'].append(time.process_time()-before)
        for level in ALPHAS:
            before = time.process_time()
            fast = tree.read(grid, level)
            times[str(level)].append(time.process_time()-before)
            if fast != (hit if hit.pvalue <= level else None):
                raise ArithmeticError('threshold index differs from scan')
    result = dict(group=i, seed=SEEDS[i//8], valid=valid, p=hit.pvalue,
                  right=bool(valid and hit.message == message),
                  ber=(hit.message ^ message).bit_count()/bits)
    if table.independent:
        result['analytic'] = {str(a): asdict(expected(grid, bits, a, table.own(message))
                                             if valid else Outcome(0., 0., 1.))
                              for a in LEVELS}
    return result


def negative(work):
    results = {}
    for bits in BITS:
        result = {}
        for group in NULL:
            data = np.load(work.parent/('evidence_'+group+'.npz'))
            grids = [fast_board(costs(x)) if ok else None
                     for x, ok in zip(data['semantic'], data['valid'], strict=True)]
            outcomes = []
            for seed in SEEDS:
                table = book(seed, bits)
                ps = [scan(grid, table).pvalue if grid is not None else 1. for grid in grids]
                outcomes.append([sum(p <= a for p in ps) for a in ALPHAS])
            result[group] = dict(n=len(grids), counts=outcomes)
        results[str(bits)] = result
    return results


def summarize(raw):
    stats = {}
    for label, rows in raw.items():
        fixed = {str(a): aggregate_fixed(rows, a) for a in LEVELS}
        for a in LEVELS:
            fixed[str(a)]['per_seed'] = [
                [sum(r['valid'] and r['p'] <= a and r['right'] for r in rows if r['seed'] == seed),
                 sum(r['valid'] and r['p'] <= a and not r['right'] for r in rows if r['seed'] == seed)]
                for seed in SEEDS]
        stats[label] = {'observed': fixed}
        if 'analytic' in rows[0]:
            stats[label]['expected'] = {str(a): aggregate_expected(rows, a) for a in LEVELS}
    return stats


def check(stats):
    def val(method, mode):
        return stats[f'16/{method}/{mode}']['expected']['0.01']['correct']
    def cli(bits, minimum):
        return stats[f'{bits}/Pair8/A']['observed']['0.01']['correct'] >= minimum
    return dict(clean=val('Pair8','A') >= .80,
                para=val('Pair8','PAWS') >= .45,
                gain=val('Pair8','PAWS')-val('One','PAWS') >= .10,
                de=val('Pair8','DE') >= .40,
                cli8=cli(8,20), cli16=cli(16,18))


def run(work, dest):
    start = time.process_time()
    frozen = json.loads((work/'chosen.json').read_text())
    groups = frozen['groups']
    if [(g['seed'], g['short']) for g in groups] != tasks():
        raise ValueError('unexpected key order')
    incoming = json.loads((work/'extract.json').read_text())
    if incoming['edited'] != digest(work/'edited.json'):
        raise ValueError('changed edits')
    with np.load(work/'scores.npz') as data:
        grids = {key: fast_board(data[key]) for key in data.files}
    raw = {}
    timing = dict(scan=[], build=[], **{str(a): [] for a in ALPHAS})
    for i, group in enumerate(groups):
        for bits in BITS:
            msg = group['short' if bits == 8 else 'long']
            for name in METHODS:
                key = f"{i}-{group['selection'][name]}"
                layers = 1 if name == 'One' else 8
                table = book(group['seed'], bits, layers)
                if table.own(msg).tolist() != group['plans'][:layers]:
                    raise ValueError('source was not a member of its group')
                variants = [(name, 'semantic', table)]
                if name in ('One', 'Pair8'):
                    rng = np.random.default_rng([RS_SEED, i, bits, layers])
                    rs = conditional_rs(bits, msg, table.own(msg), rng)
                    variants.extend([(name+'_rs', 'semantic', rs), (name+'_lex', 'lex', table)])
                for variant, feature, table_used in variants:
                    for mode in VIEWS:
                        grid = grids[key+'_'+mode+'_'+feature]
                        ok = incoming['rows'][key][mode]['valid']
                        item = decision(grid, table_used, i, msg, bits, ok, timing,
                                        speed=variant == 'Pair8')
                        raw.setdefault(f'{bits}/{variant}/{mode}', []).append(item)
        if i % 4 == 3:
            print('scanned groups', i+1, 'CPU', round(time.process_time()-start, 1), flush=True)
    stats = summarize(raw)
    quality = {}
    for name in METHODS:
        keys = [f"{i}-{g['selection'][name]}" for i, g in enumerate(groups)]
        quality[name] = {view: views_report([incoming['rows'][k][view] for k in keys])
                         for view in VIEWS}
    agree = sum(g['selection']['A8'] == g['selection']['Pair8'] for g in groups)
    overlaps = sum(g['selection']['One'] == g['selection']['Pair8'] for g in groups)
    report = dict(protocol=frozen['protocol'], seeds=SEEDS, levels=LEVELS, agreement=agree,
                  first_overlap=overlaps, sanity=json.loads((work/'sanity.json').read_text()),
                  prepared={k: v for k, v in frozen.items() if k != 'groups'},
                  edit=json.loads((work/'edit_meta.json').read_text()),
                  extract={k: v for k, v in incoming.items() if k != 'rows'},
                  wrong_key=negative(work), timings_s=timing, quality=quality, stats=stats,
                  gate=check(stats), cpu_s=time.process_time()-start)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (work/'rows.json').write_text(json.dumps(raw, separators=(',', ':'), allow_nan=False)+'\n')
    print(report['gate'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('dest', type=Path)
    run(**vars(parser.parse_args()))
