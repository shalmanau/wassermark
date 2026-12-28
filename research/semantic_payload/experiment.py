"""Semantic payload evaluation. No oracle alignment, key search or retries."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from research.content.geometry import split_text
from .author import PEER, plans
from .books import SCHEMES, board, conditional, decode, fresh, iid_probability, rs_probability
from .channel import ALPHAS, BITS, Outcome
from .reader import canonical, costs, vocab
from .transform import VIEWS


SEEDS = (2027, 2039, 2053)
NEG = 2048
NULL_SEED = 220759
ALL = (*VIEWS, 'EXT')
BOARDS = ('soft', 'hard', 'lex')


def average(vals):
    return float(np.mean(vals))


def load(work):
    descriptors, _ = vocab()
    data, summary = {}, {}
    view_texts = json.loads((work/'views.json').read_text())
    for name in (*ALL, 'NULL'):
        reading = []
        with np.load(work/('evidence_'+name+'.npz')) as file:
            valid = file['valid']
            semantic = file['semantic']
            lex = file['lex']
            for row, raw, ok in zip(semantic, lex, valid, strict=True):
                if not ok:
                    reading.append(None)
                    continue
                start = time.process_time()
                soft = board(costs(row))
                ms = (time.process_time()-start)*1.e3
                reading.append(dict(soft=soft, hard=board(costs(row, hard=True)),
                                    lex=board(costs(raw)), board_ms=ms))
            summary[name] = dict(n=len(valid), usable=int(valid.sum()),
                windows=average(file['windows']), mean_warm_ms=average(file['warm_ms']),
                median_warm_ms=float(np.median(file['warm_ms'])),
                mean_board_ms=average([r['board_ms'] for r in reading if r]))
        if name != 'NULL':
            ids = PEER if name == 'EXT' else range(len(valid))
            texts = view_texts[name]
            words = [canonical(t).split() for t in texts]
            pairs = [(set(w), set(canonical(view_texts['A'][i]).split())) for w, i in zip(words, ids, strict=True)]
            original = [set(zip(w, w[1:])) for w in words]
            shared = [len(g & h)/max(len(g | h), 1) for i, g in enumerate(original) for h in original[i+1:]]
            expected = plans()[list(ids)]
            correct = (semantic.argmax(2) == expected) & valid[:, None]
            summary[name].update(
                words=average([len(w) for w in words]), shortest=min(map(len, words)),
                longest=max(map(len, words)), sentences=average([len(split_text(t)) for t in texts]),
                jaccard_a=average([len(u & v)/max(len(u | v), 1) for u, v in pairs]),
                between_bigram_jaccard=average(shared),
                role_hits={key: int(count) for key, count in zip(descriptors, correct.sum(0), strict=True)},
                error_count_histogram=np.bincount((~correct).sum(axis=1), minlength=11).tolist(),
                symbol_accuracy=average(correct))
        data[name] = reading
    return data, summary


def exact(rows, bits, alpha, indices, source_plans):
    m = 2**bits
    result = {}
    for mode in BOARDS:
        outcomes = []
        forced = []
        for row, index in zip(rows, indices, strict=True):
            if not row:
                outcomes.append(Outcome(0., 0., 1.))
                forced.append(0.)
            else:
                x = source_plans[index]
                outcomes.append(iid_probability(row[mode], bits, alpha, x))
                forced.append(iid_probability(row[mode], bits, 1., x).correct)
        good = average([z.correct for z in outcomes])
        bad = average([z.wrong for z in outcomes])
        mandatory = average(forced)
        stats = dict(correct=good, wrong=bad, refuse=average([z.refuse for z in outcomes]),
                     wrong_given_answer=bad/(good+bad) if good+bad > 0 else None)
        if all(r is not None for r in rows):
            stats.update(forced=mandatory, forced_ber=max(0., 1.-mandatory)*m/(2.*(m-1)))
        result[mode] = stats
    d = [row['hard'].effective(source_plans[i]) if row else 10
         for row, i in zip(rows, indices, strict=True)]
    result['rs'] = dict(correct=average([rs_probability(bits, alpha, errors) for errors in d]))
    result['direct'] = dict(correct=average([errors == 0 for errors in d]))
    return result


def estimate_explicit(rows, bits, indices, source_plans):
    counts = {(mode, alpha): Counter() for mode in SCHEMES for alpha in ALPHAS}
    by_seed = {}
    reading = {mode: [] for mode in SCHEMES}
    build = []
    for seed in SEEDS:
        local = Counter()
        for row, i in zip(rows, indices, strict=True):
            begin = time.process_time()
            active, books = conditional(bits, seed, i, source_plans[i])
            build.append((time.process_time()-begin)*1.e3)
            for mode in SCHEMES:
                if row is None:
                    winner, p = None, 1.
                else:
                    grid = row['soft' if mode in ('soft', 'rs_soft') else 'hard']
                    begin = time.process_time()
                    winner, p = decode(grid, books[mode], mode)
                    reading[mode].append((time.process_time()-begin)*1.e3)
                for alpha in ALPHAS:
                    decision = ('refuse' if p > alpha or winner is None else
                                'correct' if winner == active else 'wrong')
                    counts[mode, alpha][decision] += 1
                    if decision == 'correct':
                        local[mode, alpha] += 1
        by_seed[seed] = local
    sample = {}
    for alpha in ALPHAS:
        report = sample[str(alpha)] = {}
        for mode in SCHEMES:
            counter = counts[mode, alpha]
            if counter.total() != len(rows)*len(SEEDS):
                raise ArithmeticError('missing explicit book')
            report[mode] = dict(n=counter.total(), correct=counter['correct'], wrong=counter['wrong'],
                              refuse=counter['refuse'], by_seed=[by_seed[k][mode, alpha] for k in SEEDS])
    return dict(counts=sample, mean_build_all_ms=average(build),
                read_ms={k: average(v) if v else None for k, v in reading.items()})


def absent(data, bits):
    rng = np.random.default_rng(np.random.SeedSequence([NULL_SEED, bits]))
    cycle = [(name, row) for name, rows in data.items() if name != 'EXT' for row in rows]
    outcomes = []
    for i in range(NEG):
        name, row = cycle[i % len(cycle)]
        book = fresh(bits, rng)
        p = decode(row['soft'], book, 'soft')[1] if row else 1.
        outcomes.append((name, p))
    report = {}
    for alpha in ALPHAS:
        hits = Counter(name for name, p in outcomes if p <= alpha)
        exact_ci = binomtest(hits.total(), NEG).proportion_ci(confidence_level=.95, method='exact')
        report[str(alpha)] = dict(n=NEG, k=hits.total(), rate=hits.total()/NEG,
             ci95=[float(exact_ci.low), float(exact_ci.high)],
             by_view={k: dict(n=v, k=hits[k]) for k, v in Counter(x for x, _ in outcomes).items()})
    return report


def run(work, dest):
    start = time.process_time()
    data, info = load(work)
    selected = plans()
    report = {}
    for bits in BITS:
        frames = {}
        for view in ALL:
            rows = data[view]
            ix = PEER if view == 'EXT' else range(len(rows))
            analytic = {str(a): exact(rows, bits, a, ix, selected) for a in ALPHAS}
            actual = estimate_explicit(rows, bits, ix, selected)
            frames[view] = dict(exact=analytic, explicit=actual)
            info[view][f'warm_{bits}_ms'] = (info[view]['mean_warm_ms']+info[view]['mean_board_ms']
                                            +(actual['read_ms']['soft'] or 0.))
            print('completed', bits, view, flush=True)
        report[str(bits)] = dict(frames=frames, absent=absent(data, bits))
        print('completed null', bits, flush=True)
    primary = report['16']['frames']
    upper = {name: rows['exact']['0.01']['soft']['correct'] for name, rows in primary.items()}
    explicit = primary['RU']['explicit']['counts']['0.01']['rs_soft']
    gate = dict(ru=upper['RU'] >= .75, original=upper['A'] >= .9,
                alternate=upper['B'] >= .7, back=upper['BACK'] > .5,
                length=info['A']['words'] <= 230.,
                speed=max(info[v]['warm_16_ms'] for v in VIEWS) <= 2500.,
                vs_rs=upper['RU']-primary['RU']['exact']['0.01']['rs']['correct'] >= .03,
                vs_rs_soft=upper['RU']-explicit['correct']/explicit['n'] >= .03)
    result = dict(protocol='424ff78', external_plan='4ea02ac', generation='0e4be34', seeds=list(SEEDS),
                  controls_seed=NULL_SEED, inputs=json.loads((work/'transform.json').read_text()),
                  extraction=json.loads((work/'evidence.json').read_text()), data=info, books=report,
                  quantitative_gate=gate, cpu_s=time.process_time()-start)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)+'\n')
    print('saved report', dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('dest', type=Path)
    run(**vars(parser.parse_args()))
