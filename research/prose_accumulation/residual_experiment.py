"""Whole SEFD answers only, with their actual once- and twice-rewritten texts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri

from wassermark.minilm import MiniLM
from .corpus import HASHES, digest, eligible, entry, pathname, plain, signature
from .residual import accounting, level, marginal, orthogonal_race, preserved


SOURCE = dict(HASHES, opt_13b='c9af91c47712a55b9eaf888dd2a4a0f6a4d1172e7aa26c8a39b2f7a87bd1e682')
PREFIX = 'Answer the following question in 200-250 words.\n'
TARGET = (168, 640)
ALPHAS = (.01, .001)
FEATURES = ('Slope', 'Sum')
PRIOR = {'unequal': np.array([.60, .30, .10]), 'uniform': np.full(3, 1./3)}
POLICIES = ('Mix', 'Max', 'Residual', 'Narrow', 'Race')
CHANNELS = ('clean', 'p1', 'p2', 'joint_p1', 'joint_p2')
SEED = 873181
DRAWS = 32768


def grouped(root):
    sources = {}
    lo, hi = TARGET
    for name, expected in SOURCE.items():
        path = pathname(root, name)
        if digest(path) != expected:
            raise ValueError(f'changed SEFD data for {name}')
        rows = {}
        with path.open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                tag = signature(row['prefix'].removeprefix(PREFIX))
                if tag in rows or not lo <= i < hi or not eligible(plain(row['gen_completion'])):
                    rows[tag] = None
                else:
                    rows[tag] = (i, row)
        sources[name] = rows
    result = []
    for tag in sources[next(iter(SOURCE))]:
        candidates = [m.get(tag) for m in sources.values()]
        if not all(candidates):
            continue
        i = candidates[0][0]
        if not all(c[0] == i for c in candidates):
            raise ValueError('conflicting question ID')
        result.append((i, [entry(c[1]) for c in candidates]))
    if len(result) != 18:
        raise ValueError('membership changed')
    return result


def vector(encoded, style):
    x = np.asarray(encoded, dtype=float).reshape(-1, 384)
    if style == 'Slope':
        weights = np.cos(np.pi*(np.arange(len(x))+.5)/max(1, len(x)))
    elif style == 'Sum':
        weights = np.ones(len(x))
    else:
        raise ValueError(style)
    z = weights@x
    return z/max(1.e-10, np.linalg.norm(z)) if np.linalg.norm(z) > 1.e-10 else np.zeros(384)


def coupled_scores(x, y, rng, draws=DRAWS):
    """The generation side is compressed using source directions alone."""
    basis, r = np.linalg.qr(x.T, mode='reduced')
    x_small = r.T
    g = rng.normal(size=(draws, x_small.shape[1]))
    z = g@x_small.T
    onto = y@basis
    residual = y-onto@basis.T
    _, rest = np.linalg.qr(residual.T, mode='reduced')
    after = g@onto.T + rng.normal(size=(draws, len(rest)))@rest
    before = np.vstack((x, y))
    joint = np.block([[x_small, np.zeros((len(x), len(rest)))], [onto, rest.T]])
    if np.max(np.abs(before@before.T-joint@joint.T)) > 1.e-9:
        raise ArithmeticError('changed score law')
    return x_small, g, z, after


def rates(order, z, after, valid):
    idx = np.arange(len(order))
    edited = after.reshape(len(order), 2, -1)[idx, :, order]
    rows = {}
    for alpha in ALPHAS:
        threshold = -ndtri(alpha)
        success = z[idx, order] >= threshold
        first, second = ((edited >= threshold) & valid[:, order].T).T
        events = (success, first, second, first & success, second & success)
        rows[str(alpha)] = {name: int(values.sum())
                            for name, values in zip(CHANNELS, events, strict=True)}
    return rows


def compare(x, g, z, y, valid, p, seed):
    mix, fill, narrow = [np.random.default_rng(s) for s in seed.spawn(3)]
    choices = dict(Mix=mix.choice(len(p), p=p, size=len(g)), Max=z.argmax(axis=1))
    costs = {}
    for name, a, rng in [('Residual', level(p), fill), ('Narrow', .01, narrow)]:
        start = time.process_time()
        selected = preserved(x, p, z, rng, a=a)
        elapsed = time.process_time()-start
        choices[name] = selected.index
        costs[name] = dict(**accounting(selected, p, a), cpu_s=elapsed)
        for alpha in ALPHAS:
            if alpha > a:
                raise ArithmeticError('misaligned threshold')
            hit = z.max(axis=1) >= -ndtri(alpha)
            if np.any(choices[name][hit] != choices['Max'][hit]):
                raise ArithmeticError('changed index on clean positive')
    choices['Race'], full_rank = orthogonal_race(x, p, g, choices['Mix'])
    out = {}
    for name, selected in choices.items():
        law = marginal(selected, p)
        if name in ('Narrow', 'Residual') and not law['within']:
            raise ArithmeticError('marginal frequencies outside screen')
        out[name] = dict(law=law, rates=rates(selected, z, y, valid))
    for name in ('Narrow', 'Residual'):
        for alpha in ALPHAS:
            for key in ('clean', 'joint_p1', 'joint_p2'):
                if out[name]['rates'][str(alpha)][key] != out['Max']['rates'][str(alpha)][key]:
                    raise ArithmeticError('lost joint success')
    return dict(policies=out, costs=costs, full_rank=full_rank)


def evaluate(question, sources, encoder):
    start = time.process_time()
    texts = [[row.clean, row.dipper, row.twice] for row in sources]
    names = list(dict.fromkeys(t for triplet in texts for version in triplet for t in version if t))
    vectors = {t: encoder.encode(t) for t in names}
    def encoded(i, j):
        return [vectors[s] for s in texts[i][j] if s]
    info = dict(question=question, inputs=len(names), encode_s=time.process_time()-start,
                lengths=[[len(v) for v in group] for group in texts],
                words=[[len(' '.join(t).split()) for t in group] for group in texts],
                links=[list(s.links) for s in sources])
    for f, name in enumerate(FEATURES):
        rng, a, b = np.random.SeedSequence([SEED, question, f]).spawn(3)
        x = np.stack([vector(encoded(i, 0), name) for i in range(len(sources))])
        if np.any(np.linalg.norm(x, axis=1) < .99):
            raise ArithmeticError('bad source feature')
        y = np.stack([vector(encoded(i, j), name) for j in (1, 2) for i in range(len(sources))])
        valid = np.array([[s.links[0] for s in sources], [all(s.links) for s in sources]])
        valid &= np.linalg.norm(y, axis=1).reshape(2, -1) > .99
        small, g, z, after = coupled_scores(x, y, np.random.default_rng(rng))
        info[name] = dict(valid=valid.tolist(),
                          transfer=np.sum(y.reshape(2, len(x), -1)*x[None, :, :], axis=2).tolist())
        for (regime, p), seed in zip(PRIOR.items(), (a, b), strict=True):
            info[name][regime] = compare(small, g, z, after, valid, p, seed)
    return info


def collect(rows, feature, regime):
    records = [r[feature][regime] for r in rows]
    response = {}
    for name in POLICIES:
        by_question = [a['policies'][name] for a in records]
        tv = [q['law']['tv'] for q in by_question]
        combined = {str(alpha): {key: sum(q['rates'][str(alpha)][key] for q in by_question)
                                  for key in CHANNELS} for alpha in ALPHAS}
        law = np.sum([q['law']['counts'] for q in by_question], axis=0)
        item = dict(mean_tv=float(np.mean(tv)), max_tv=float(max(tv)), counts=law.tolist(),
                    pooled_tv=float(np.sum(np.abs(law/law.sum()-PRIOR[regime]))/2.),
                    rates=combined)
        if name in ('Residual', 'Narrow'):
            item.update(extra=float(np.mean([r['costs'][name]['extra'] for r in records])),
                        max_trials=max(r['costs'][name]['max_proposals'] for r in records))
        response[name] = item
    return response


def run(root, model, sanity, dest):
    if json.loads(sanity.read_text())['summary']['discrepancies'] != 0:
        raise ValueError('complete synthetic screen first')
    start = time.process_time()
    population = grouped(root)
    encoder = MiniLM(model)
    rows = []
    for q, answers in population:
        rows.append(evaluate(q, answers, encoder))
        print('completed', q, len(rows), 'of', len(population), flush=True)
    stats = {f: {regime: collect(rows, f, regime) for regime in PRIOR} for f in FEATURES}
    n = DRAWS*len(rows)
    p = stats['Slope']['unequal']['Residual']['rates']['0.01']
    gate = dict(clean=p['clean']/n >= .02, first=p['p1']/n >= .012,
                joint_first=p['joint_p1']/n >= .005)
    summary = dict(protocol='43f9e1e', source=SOURCE, seed=SEED, draws=DRAWS, n=n,
                   per_question=rows, stats=stats, gate=gate, cpu_s=time.process_time()-start)
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(gate, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'model', 'sanity', 'dest'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
