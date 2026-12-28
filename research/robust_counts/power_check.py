"""Finite-state verification for POWER. No model, source texts or private keys."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_hermitenorm, xlogy
from scipy.stats import binom

GAMMA = .2
SIGMA = .4
ALPHAS = (.01, .001)


def threshold(n, alpha):
    t = int(binom.isf(alpha, n, GAMMA))+1
    if not binom.sf(t-1, n, GAMMA) <= alpha < binom.sf(t-2, n, GAMMA):
        raise ArithmeticError('unsupported tail')
    return t


def h(r, x, b, eta, s):
    return 1.+np.expm1(s)*ndtr((x-b)/np.sqrt(r+eta))


def suffix_tree(values, p):
    levels = [values]
    for pos in reversed(range(len(p))):
        q = levels[0].reshape(len(values), -1, 2)
        levels.insert(0, q[:, :, 0]*p[pos]+q[:, :, 1]*(1.-p[pos]))
    return levels


def small():
    p = np.array([.95, .75, .25, .50, .13, .85])
    n = len(p)
    tape = np.array(list(product([0, 1], repeat=2*n)), dtype=float).reshape(-1, 2, n)
    weight = GAMMA**tape.sum(axis=(1, 2))*(1-GAMMA)**(2*n-tape.sum(axis=(1, 2)))
    paths = np.array(list(product([0, 1], repeat=n)))
    prob = np.prod(np.where(paths == 0, p, 1.-p), axis=1)
    count1 = paths.sum(axis=1)
    prefix = np.pad(np.cumsum(tape, axis=2), ((0, 0), (0, 0), (1, 0)))
    total = prefix[:, 0, n-count1]+prefix[:, 1, count1]
    normalizer = SIGMA*np.sqrt(n)
    z = (total-n*GAMMA)/normalizer
    base = suffix_tree(z, p)
    rho = float(prob@np.abs(count1[:, None]-count1[None, :])@prob/n)
    forecast_error = 0.
    for t, first in enumerate(p):
        current = np.array(list(product([0, 1], repeat=t)), dtype=int).sum(axis=1)
        forecast = 0.
        for c in (0, 1):
            future = np.ones(1)
            for x in p[t+1:]:
                v = x if not c else 1.-x
                future = np.convolve(future, [1.-v, v])
            num = current if c else t-current
            val = tape[:, c, num[:, None]+np.arange(n-t)]@future
            forecast += val*(1.-2.*c)/normalizer
        expected = base[t+1][:, 0::2]-base[t+1][:, 1::2]
        forecast_error = max(forecast_error, float(np.max(np.abs(forecast-expected))))
    results = []
    errors = [forecast_error]
    for alpha in ALPHAS:
        tau = threshold(n, alpha)
        b = (tau-.5-n*GAMMA)/normalizer
        active = total >= tau
        s = 6.
        oracle = suffix_tree(np.exp(s*active), p)
        exact = oracle[-1]/oracle[0]
        goal = np.sum(weight[:, None]*prob[None, :]*active*exact)
        false = np.sum(weight[:, None]*prob[None, :]*active)
        errors.append(float(abs(false-binom.sf(tau-1, n, GAMMA))))
        for eta in (.1, .5):
            likelihood, direct = np.ones_like(base[0]), np.ones_like(base[0])
            variance = np.zeros_like(base[0])
            kl = 0.
            for t, first in enumerate(p):
                q = np.array([first, 1.-first])
                after = base[t+1].reshape(len(tape), -1, 2)
                step = np.sum((after-base[t][:, :, None])**2*q, axis=-1)
                variance += step
                left = np.maximum(0., rho-variance)
                factor = h(left[:, :, None], after, b, eta, s)
                density = factor/np.sum(factor*q, axis=-1, keepdims=True)
                pref = prob.reshape(2**t, -1).sum(axis=1)
                costs = np.sum(q*density*np.log(density), axis=-1)
                kl += float(np.sum(costs*weight[:, None]*pref[None, :]*likelihood))
                likelihood = (likelihood[:, :, None]*density).reshape(len(tape), -1)
                variance = np.repeat(variance, 2, axis=1)
                direct = (np.repeat(direct, 2, axis=1)*oracle[t+1]
                          /np.repeat(oracle[t], 2, axis=1))
            joint = weight[:, None]*prob[None, :]*likelihood
            mismatch = float(abs(kl-np.sum(joint*np.log(likelihood))))
            log_ratio = np.log(h(0., z, b, eta, s)/h(rho, base[0], b, eta, s))
            diff = np.abs(np.log(likelihood)-log_ratio)
            u = 1./SIGMA
            upper = np.expm1(s)*(np.abs(variance-rho)/eta+
                                  u**3/(np.sqrt(n)*eta**1.5)+u**4/(n*eta**2))
            if np.any(diff > upper):
                raise ArithmeticError('normalization error exceeds bound')
            direct_error = float(np.max(np.abs(direct-exact)))
            mass_error = float(np.max(np.abs(likelihood@prob-1.)))
            errors.extend([mismatch, direct_error, mass_error])
            results.append(dict(alpha=alpha, threshold=tau, eta=eta, s=s, achieved=float(joint[active].sum()),
                                oracle_at_same_s=float(goal), null=float(false), kl=kl, kl_error=mismatch,
                                direct_error=direct_error, mass_error=mass_error,
                                max_log_error=float(diff.max()), max_fraction=float((diff/upper).max())))
    if max(errors) > 1.e-9:
        raise ArithmeticError('exact verification failed')
    return dict(n_steps=n, keys=len(tape), paths=len(paths), rho=rho,
                forecast_error=forecast_error, maximum=max(errors), rows=results)


def optimal_indicator(masses, p, price):
    reachable = p > 0.
    max_cost = -float(masses[reachable]@np.log(p[reachable]))
    if price >= max_cost:
        return None, float(masses[reachable].sum())
    logp = np.log(p, out=np.full_like(p, -np.inf), where=reachable)
    logq = np.log(1.-p, out=np.full_like(p, -np.inf), where=p < 1.)

    def tilt(s):
        den = np.logaddexp(logq, s+logp)
        hit = float(masses@np.exp(s+logp-den))
        return s*hit-float(masses@den), hit

    right = 1.
    while tilt(right)[0] < price:
        right *= 2.
    s = brentq(lambda value: tilt(value)[0]-price, 0., right)
    return float(s), tilt(s)[1]


def limiting(alpha, rho, price):
    nodes, weights = roots_hermitenorm(128)
    prob = ndtr((np.sqrt(1.-rho)*nodes+ndtri(alpha))/np.sqrt(rho))
    return optimal_indicator(weights/np.sqrt(2*np.pi), prob, price)


def cost_bernoulli(p):
    return xlogy(p, 2.*p)+xlogy(1.-p, 2.*(1.-p))


def population(n):
    different = 2.*GAMMA*(1.-GAMMA)
    upper = min(n, int(binom.isf(1.e-14, n, different)))
    d = np.arange(upper+1)[:, None]
    c = np.arange(n+1)[None, :]
    masses = (binom.pmf(d, n, different)*binom.pmf(c, n-d, GAMMA**2/(1.-different)))
    omitted = float(binom.sf(upper, n, different))
    if omitted > 1.e-13 or abs(masses.sum()-1.) > 1.e-12:
        raise ArithmeticError('tail truncation too large')
    return d, c, masses, omitted


def disjoint(n, alpha, eta, s):
    tau = threshold(n, alpha)
    d, c, weights, omitted = population(n)
    norm = SIGMA*np.sqrt(n)
    b = (tau-.5-n*GAMMA)/norm
    idx = np.arange(2*n+1)
    mass = np.zeros((len(d), len(idx)))
    valid = d+c <= n
    mass[np.nonzero(valid)[0], (2*c+d)[valid]] = weights[valid]
    kl = 0.
    for u in range(len(d)-1):
        active = mass[u+1:]
        r = max(0., .5-(u+1)/(4.*norm**2))
        h0 = h(r, ((idx-1)/2.-n*GAMMA)/norm, b, eta, s)
        h1 = h(r, ((idx+1)/2.-n*GAMMA)/norm, b, eta, s)
        prob = h1/(h0+h1)
        kl += float(active.sum(axis=0)@cost_bernoulli(prob))
        nxt = active*prob[None, :]
        prev = active-nxt
        active[:, 1:] = nxt[:, :-1]
        active[:, 0] = 0.
        active[:, :-1] += prev[:, 1:]
    if abs(mass.sum()-1.) > 1.e-10 or np.sum(mass[:, 1::2]) > 1.e-11:
        raise ArithmeticError('flow error')
    achieved = float(mass[:, 2*tau:].sum())
    base = binom.sf(tau-c-1, d, .5)
    prior = float(np.sum(base*weights))
    if abs(prior-binom.sf(tau-1, n, GAMMA)) > 1.e-10:
        raise ArithmeticError('base probability mismatch')
    keep = weights > 0.
    if kl <= 1.e-14:
        raise ArithmeticError('zero tilt')
    s_star, best = optimal_indicator(weights[keep], base[keep], kl)
    expected_d = float(np.sum(d*weights))
    q = brentq(lambda value: expected_d*cost_bernoulli(value)-kl, .5, 1.)
    linear = float(np.sum(weights*binom.sf(tau-c-1, d, q)))
    if max(achieved, linear) > best+1.e-8:
        raise ArithmeticError('indicator bound violation')
    return dict(n=n, alpha=alpha, threshold=tau, eta=float(eta), s=s, kl=kl, power=achieved,
                linear=linear, optimum=best, optimal_s=s_star, null=prior, omitted=omitted)


def run():
    start = time.process_time()
    tiny = small()
    rows, limit = [], {}
    for alpha in ALPHAS:
        s, goal = limiting(alpha, .5, 1.)
        limit[str(alpha)] = dict(s=s, power=goal, mean=float(ndtr(ndtri(alpha)+1.)))
        for n in (32, 64, 256):
            for eta in (.02, .10, .50, 1./np.sqrt(np.log(n+2.))):
                row = disjoint(n, alpha, eta, s)
                rows.append(row)
                print(n, alpha, round(eta, 3), 'KL %.4f, power %.4f, mean %.4f, max %.4f' %
                      (row['kl'], row['power'], row['linear'], row['optimum']), flush=True)
    gain = max(r['power']-r['linear'] for r in rows if r['n'] == 256 and r['alpha'] == .01
               and r['eta'] <= .1)
    return dict(protocol='4e888d5', enumeration=tiny, limit=limit, disjoint=rows,
                gain=float(gain), passed=bool(gain >= .02), cpu_s=time.process_time()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.parse_args().out.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')
