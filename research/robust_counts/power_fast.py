"""Finite conditional tilt over six independent, frozen Fast logit schedules."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import log_ndtr, ndtr

from research.clock_race.frozen import versions
from .pilot import prepare
from .power_check import ALPHAS, GAMMA, SIGMA, limiting, threshold
from wassermark.clock_race import Classes
from wassermark.count_mark import CountMark, Certificate, binomial_upper
from wassermark.count_tilt import poisson_mean
from wassermark.prose_token import ProseToken


SEED = 673941
TRAIN = 16
DRAWS = 128
ARMS = dict(mean=(0., False), hit02=(.02, False), hit10=(.1, False),
            guard02=(.02, True), guard10=(.1, True), approx02=(.02, True))
EXACT = tuple(ARMS)[:-1]


@lru_cache(maxsize=256)
def cutoff(n, guard):
    return threshold(n+4, .01)+2 if guard else threshold(n, .01)


def forecast(prob, centered):
    """E[q(K+k)-gamma] on every possible prefix count k; K counts later draws."""
    pmf = np.ones(1)
    h = centered.copy()
    rows = []
    m = 0.
    for p in reversed(prob):
        rows.append(h)
        m += p*h[0]
        h = (1.-p)*h[:-1]+p*h[1:]
        pmf = np.convolve(pmf, [1.-p, p])
    u = np.cumsum(pmf[:0:-1])[::-1]
    if abs(m-u@centered) > 1.e-10:
        raise ArithmeticError('inconsistent initial forecast')
    return rows[::-1], m, float(u@(1.-u))


@dataclass
class Row:
    pos: int
    step: object
    p: np.ndarray
    idx: np.ndarray
    uniform: float
    h: np.ndarray | None = None
    approx: np.ndarray | None = None
    local: np.ndarray | None = None


class Schedule:
    def __init__(self, data, cls, freq, source, rep, *, training):
        stamp = time.process_time()
        streams = np.random.SeedSequence([SEED, source, int(training), rep]).spawn(4)
        field, visible, rng = [np.random.default_rng(s) for s in streams[:3]]
        self.edits = streams[3]
        self.reader = CountMark(cls, field.bytes(32))
        self.wrong = CountMark(cls, field.bytes(32))
        steps, _, order, self.regret = data
        self.output = [-1]*len(steps)
        self.rows = []
        opportunities, lookup = [], {}
        for step, pos in zip(steps, order, strict=True):
            raw = min(len(step.p)-1, int(step.p.cumsum().searchsorted(visible.random(), 'right')))
            if not step.labels[raw]:
                self.output[pos] = int(step.ids[raw])
                continue
            idx = []
            for local, code in enumerate(step.active):
                if code not in lookup:
                    lookup[code] = len(lookup)
                    opportunities.append([])
                idx.append(lookup[code])
                opportunities[idx[-1]].append((len(self.rows), local, step.conditional[local]))
            row = Row(pos, step, step.conditional, np.array(idx), float(rng.random()))
            row.local = np.arange(len(idx))
            width = max(len(opportunities[i]) for i in idx)
            row.h = np.empty((len(idx), width))
            if not training:
                row.approx = np.empty_like(row.h)
            self.rows.append(row)
        self.codes = list(lookup)
        self.n = n = len(self.rows)
        if not n:
            raise ValueError('no visible events')
        self.scale = SIGMA*np.sqrt(n)
        self.tapes = []
        initial = rho = 0.
        for c, opp in zip(self.codes, opportunities, strict=True):
            count = len(opp)
            rate = freq.get(c, 0.) if not training else 0.
            length = count+8*int(rate > 0.)
            cells = np.array([self.reader.indicator(c, k) for k in range(length)], dtype=float)
            self.tapes.append(np.r_[0., cells[:count].cumsum()])
            cells -= GAMMA
            hs, m, r = forecast([p for i, j, p in opp], cells[:count])
            initial += m
            rho += r
            for k, (t, j, _) in enumerate(opp):
                self.rows[t].h[j, :k+1] = hs[k]
                if not training:
                    if rate:
                        pmf = np.fromiter(poisson_mean(max(12., 64.-.65*t)*rate), dtype=float)
                        approx = np.correlate(cells[:k+9], pmf, mode='valid')
                    else:
                        approx = cells[:k+1]
                    self.rows[t].approx[j, :k+1] = approx
        self.m0 = initial/self.scale
        self.rho = rho/n
        self.prep_ms = (time.process_time()-stamp)*1.e3

    def trial(self, name, strength, cert=None):
        eta, guard = ARMS[name]
        approx = name == 'approx02'
        before = time.process_time()
        n = self.n
        b = (cutoff(n, guard)-.5-GAMMA*n)/self.scale
        logk = np.log(np.expm1(strength)) if strength else -np.inf
        m, r = self.m0, self.rho
        counts = np.zeros(len(self.codes), dtype=int)
        out = self.output.copy()
        kl = maximum = loss = 0.
        for row in self.rows:
            p = row.p
            raw = (row.approx if approx else row.h)[row.local, counts[row.idx]]
            a = (raw-p@raw)/self.scale
            r = max(0., r-float(p@(a*a)))
            if eta:
                factor = np.logaddexp(0., logk+log_ndtr((m+a-b)/np.sqrt(r+eta)))
            else:
                factor = strength*raw
            e = np.exp(factor)
            den = p@e
            q = p*(e/den)
            price = max(0., float(q@factor-np.log(den)))
            kl += price
            maximum = max(maximum, price)
            step = row.step
            weights = step.p/step.visible
            adjusted = weights*np.append(e/den, 0.)[step.indices]
            z = min(len(adjusted)-1, int(adjusted.cumsum().searchsorted(row.uniform, 'right')))
            j = step.indices[z]
            if j < 0 or abs(adjusted.sum()-1.) > 1.e-10:
                raise ArithmeticError('visibility or class normalization error')
            counts[row.idx[j]] += 1
            m += a[j]
            if cert is not None:
                out[row.pos] = int(step.ids[z])
                base = weights*(step.indices >= 0)
                loss += float((adjusted-base)@self.regret[row.pos])
        if cert is None:
            return kl/len(out)
        hits = int(sum(v[k] for k, v in zip(counts, self.tapes, strict=True)))
        err = float(m-(hits-GAMMA*n)/self.scale)
        if not approx and abs(err) > 1.e-8:
            raise ArithmeticError('terminal score not recovered')
        if min(out) < 0:
            raise ArithmeticError('missing token')
        elapsed = (time.process_time()-before)*1.e3
        text = self.reader.classes.tok.decode(out, skip_special_tokens=False)
        bound = cert.check(self.reader, text, budgets=(6,))
        _, _, _, _, forced, _ = versions(cert.tok, text, np.random.default_rng(self.edits))
        read = self.reader.classes.histogram(text)
        common = (Counter(dict(zip(self.codes, counts, strict=True))) & read).total()
        direct = self.reader.detect(text)
        if direct['p'] != bound['p']:
            raise ArithmeticError('certificate inconsistent')
        scores = dict(ideal=binomial_upper(n, hits, 5), proxy=binomial_upper(n+4, hits-2, 5),
                      clean=direct['p'], forced=self.reader.detect(forced)['p'],
                      sub6=bound['replace'][6], wrong=self.wrong.detect(text)['p'])
        if scores['forced'] > scores['sub6']+1.e-12:
            raise ArithmeticError('certificate lost')
        values = dict(raw=len(out), visible=n, read=read.total(), common=common,
                      rho=self.rho, m0=self.m0, kl=kl/len(out), total_kl=kl,
                      max_step=maximum, regret=loss/len(out), err2=err**2,
                      prep_ms=self.prep_ms, draw_ms=elapsed)
        return values, scores


def calibrate(train):
    grid = {arm: {0.: 0.} for arm in EXACT}

    def cost(name, value):
        grid[name][value] = float(np.mean([s.trial(name, value) for s in train]))
        return grid[name][value]

    ends = {arm: 20. if arm == 'mean' else 80. for arm in EXACT}
    maxima = {arm: cost(arm, v) for arm, v in ends.items()}
    target = min(.07, *maxima.values())
    print('upper boundary KL', maxima, 'target', target, flush=True)
    strengths, costs = {}, {}
    for arm, end in ends.items():
        lo, hi = 0., end
        for _ in range(10):
            mid = (lo+hi)*.5
            if cost(arm, mid) > target:
                hi = mid
            else:
                lo = mid
        strengths[arm] = min(grid[arm], key=lambda v: abs(grid[arm][v]-target))
        costs[arm] = grid[arm][strengths[arm]]
        print('calibration', arm, strengths[arm], costs[arm], flush=True)
    strengths['approx02'] = strengths['guard02']
    return dict(boundary_costs=maxima, target=target, strengths=strengths, train_costs=costs)


def aggregate(groups):
    means, rates = {}, {str(a): {} for a in ALPHAS}
    for arm in ARMS:
        values = [r[arm][0] for group in groups for r in group]
        means[arm] = stats = {k: float(np.mean([d[k] for d in values])) for k in values[0]}
        stats['rmse'] = float(np.sqrt(stats.pop('err2')))
        stats['worst_step'] = float(max(d['max_step'] for d in values))
        stats['max_error'] = float(np.sqrt(max(d['err2'] for d in values)))
        for alpha in ALPHAS:
            hits = {k: np.array([[r[arm][1][k] <= alpha for r in group] for group in groups])
                    for k in groups[0][0][arm][1]}
            rates[str(alpha)][arm] = dict(hits={k: int(v.sum()) for k, v in hits.items()},
                              by_source={k: v.sum(axis=1).tolist() for k, v in hits.items()})
    n_trials = sum(map(len, groups))
    primary = rates['0.01']
    guard = primary['guard02']['hits']
    mean = primary['mean']['hits']
    guard_kl, mean_kl = [means[k]['kl'] for k in ('guard02', 'mean')]
    gates = dict(certificate=(guard['sub6']-mean['sub6'])/n_trials >= .05,
                 forced=(guard['forced']-mean['forced'])/n_trials >= -.03,
                 price=abs(guard_kl-mean_kl) <= .01 and max(guard_kl, mean_kl) <= .1,
                 useful=guard['sub6']/n_trials >= .2 and guard['forced']/n_trials >= .55)
    source = []
    for group in groups:
        source.append({k: float(np.mean([r['guard02'][0][k] for r in group]))
                       for k in ('raw', 'visible', 'read', 'common', 'rho', 'kl', 'regret')})
    # Ideal Brownian approximation, without any guarantee of accuracy at finite n.
    x = means['guard02']
    illustration = []
    for factor in (1, 2):
        n = round(factor*x['visible'])
        for reserve in (False, True):
            b = (cutoff(n, reserve)-.5-GAMMA*n)/(SIGMA*np.sqrt(n))
            price = x['total_kl']*factor
            s, chance = limiting(ndtr(-b), x['rho'], price)
            illustration.append(dict(n=n, guard=reserve, standardized_cutoff=float(b),
                                price=price, s=s, ideal_hit=chance))
    return dict(n_trials=n_trials, means=means, rates=rates, gate=gates, by_source=source,
                illustrative_normal=illustration)


def run(models, raw, counts, out):
    before = time.process_time()
    cls = Classes(ProseToken(models/'Qwen3-0.6B', method='unigram', seed=0).tok)
    cert = Certificate(cls)
    info = json.loads(counts.read_bytes())
    freq = {c.encode(): m/info['events'] for c, m in info['counts'].items()}
    refs = json.loads((Path(__file__).parents[1]/'prose_race/fast_raw.json').read_text())['rows']
    checksums = {}
    tasks = []
    for ref in refs:
        path = raw/f"{ref['index']:02}-raw.npz"
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        tasks.append(prepare(cls, path, ref))
    train = [Schedule(data, cls, freq, i, j, training=True)
             for i, data in enumerate(tasks) for j in range(TRAIN)]
    calibration = calibrate(train)
    del train
    groups = []
    for i, data in enumerate(tasks):
        group = []
        for j in range(DRAWS):
            schedule = Schedule(data, cls, freq, i, j, training=False)
            group.append({arm: schedule.trial(arm, strength, cert)
                          for arm, strength in calibration['strengths'].items()})
        groups.append(group)
        print('completed', i+1, 'of', len(tasks), flush=True)
    result = aggregate(groups)
    result.update(protocol='7c4df71', seed=SEED, train=TRAIN, draws=DRAWS, inputs=checksums,
                  calibration=calibration, counts_sha256=hashlib.sha256(counts.read_bytes()).hexdigest(),
                  cpu_s=time.process_time()-before)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['gate'], flush=True)
    for k in ARMS:
        print(k, round(result['means'][k]['kl'], 5), result['rates']['0.01'][k]['hits'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['models', 'raw', 'counts', 'out']:
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
