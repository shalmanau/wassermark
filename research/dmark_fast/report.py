"""Recompute counts and tails for B5d, with the public B5a tokenizer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom
from tokenizers import Tokenizer

from research.dmark_fast import upstream
from research.dmark_fast.run import ARMS, LEGACY_END, MODEL, VOCAB
from research.paired_prose import run as base, evaluate as paired
from wassermark.wordcode import MIN_WORDS, words

ACTIONS = ('clean', 'typed', 'sub', 'forced', 'ins', 'del',
           'text', 'actual_ids', 'with_prompt')
TAILS = ('p', 'unique_p', 'weighted_p')
ALPHAS = (.01, .001)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weighted_sf(weights, hits):
    """Integer coefficients of ∏(1+x^c). The fair bits are independent by assumption."""
    coefficients = [1]
    count = 0
    for c in weights:
        if c < 1:
            raise ValueError('Nonpositive edge weight')
        old = len(coefficients)
        coefficients.extend([0]*c)
        for k in range(old-1, -1, -1):
            coefficients[k+c] += coefficients[k]
        count += 1
    return sum(coefficients[max(0, hits):]) / (1 << count)


def inspect_score(s, ids, refuse):
    stop = next((i for i in range(1, len(ids)) if ids[i] in LEGACY_END), len(ids))
    pairs = list(zip(ids[:max(stop-1, 0)], ids[1:stop]))
    counts = Counter(pair for pair in pairs if pair[0] != 0)
    n, u = len(pairs), len(counts)
    fixed = n-sum(counts.values())
    hits, distinct = s['hits'], s['unique_hits']
    require(s['n'] == n and s['unique_n'] == u and s['stopped'] == (stop < len(ids)),
            'Detector length or legacy stop mismatch')
    require(0 <= distinct <= u and distinct <= hits <= distinct + n-u,
            'Impossible pair counts')
    z = (2*hits-n) / math.sqrt(n) if n else 0.
    p = .5 * math.erfc(z / math.sqrt(2.)) if n and not refuse else 1.
    unique = float(binom.sf(distinct-1, u, .5)) if u and not refuse else 1.
    weighted = weighted_sf(counts.values(), hits-fixed) if not refuse else 1.
    require(math.isclose(float(s['z']), z, rel_tol=1e-10)
            and math.isclose(s['p'], p, rel_tol=1e-10)
            and math.isclose(s['unique_p'], unique, rel_tol=1e-10), 'Tail mismatch')
    if n == u:
        require(math.isclose(weighted, unique, rel_tol=1e-10), 'Unit weights mismatch')
    return dict(s, weighted_p=weighted, fixed=fixed, repeated=n-u-fixed,
                variance_ratio=sum(c*c for c in counts.values())/n if n else None)


def inspect_row(r, ref, index, reader):
    tok = reader.tok
    raw = tok.decode(r['ids']).strip()
    text = raw.rstrip('\ufffd')
    initial = base.prompt(tok, ref)
    require(r['model'] == 'fast' and r['key'] == 3011 and r['seed'] == 58000+index
            and r['tokens'] == len(r['ids']) and r['text'] == text and '\ufffd' not in text
            and r['incomplete_utf8'] == (raw != text) and r['capped'] == (len(r['ids']) == 192)
            and len(r['ids']) <= r['decisions'] <= 192
            and r['prompt_tokens'] == len(initial), 'Trace or tokenizer mismatch')
    if r['arm'] != 'plain':
        require(r['decisions'] == r['left']+r['right']-r['both']+r['no_context']
                and 0 <= r['changed'] <= r['decisions']-r['no_context']
                and 0 <= r['both'] <= min(r['left'], r['right']), 'Impossible contexts')
    q = paired.quality(text, ref)
    q['complete'] = q['complete'] and not r['incomplete_utf8']
    require(q == r['quality'], 'Quality mismatch')
    views = {name:(reader.ids(v), len(words(v)) < MIN_WORDS)
             for name, v in paired.variants(text, reader)}
    short = q['words'] < MIN_WORDS
    encoded = tok.encode(text, add_special_tokens=False).ids
    views.update(text=(encoded, short), actual_ids=(r['ids'], short),
                 with_prompt=([initial[-1]]+r['ids'], short))
    require(len(views) == 25 and views.keys() == r['scores'].keys()
            and r['retokenized'] == (encoded != r['ids']), 'Wrong edit suite')
    scores = {name:inspect_score(r['scores'][name], ids, refuse)
              for name, (ids, refuse) in views.items()}
    require(scores['clean'] == scores['typed'], 'Retyping changed detection')
    return dict(r, scores=scores)


def quality_summary(rows):
    total = lambda k: sum(r[k] for r in rows)
    d = {k:sum(r['quality'][k] for r in rows)
         for k in ('nonempty', 'complete', 'answer', 'repeated', 'copied')}
    d.update({k: total(k) for k in ('tokens', 'seconds', 'sampler', 'forwards', 'decisions',
                                    'capped', 'incomplete_utf8', 'retokenized', 'evaluation_seconds')})
    d.update(mean_words=sum(r['quality']['words'] for r in rows)/len(rows),
             mean_fraction_shared=sum(r['quality']['common'] for r in rows)/len(rows),
             ms_per_token=total('seconds')*1000/max(total('tokens'), 1))
    clean = [r['scores']['clean'] for r in rows]
    d['canonical_counts'] = {k:sum(s[k] for s in clean) for k in
                             ('n', 'unique_n', 'hits', 'unique_hits', 'repeated', 'fixed', 'stopped')}
    ratios = [s['variance_ratio'] for s in clean if s['variance_ratio'] is not None]
    d['mean_variance_ratio'] = sum(ratios)/len(ratios) if ratios else None
    d['all_stopped'] = sum(s['stopped'] for r in rows for s in r['scores'].values())
    if rows[0]['arm'] != 'plain':
        d.update({k: total(k) for k in ('changed', 'both', 'left', 'right',
                                         'no_context', 'same_step_left')})
        d['changed_fraction'] = total('changed')/max(total('decisions'), 1)
    return d


def count(rows, action, field, alpha):
    def group(name):
        return name if name in ACTIONS else name.rsplit('_', 1)[0]
    pairs = [(r['scores']['clean'][field] <= alpha, s[field] <= alpha)
             for r in rows for name, s in r['scores'].items() if group(name) == action]
    require(len(pairs) == len(rows)*(5 if action in ('del', 'sub', 'ins', 'forced') else 1),
            'Wrong number of edit locations')
    return dict(n=len(pairs), detected=sum(y for x, y in pairs),
                started=sum(x for x, y in pairs), retained=sum(x and y for x, y in pairs))


def summarize(by):
    metrics = {}
    for alpha in ALPHAS:
        metrics[str(alpha)] = {
            field:{arm:{a:count(by[arm], a, field, alpha) for a in ACTIONS}
                   for arm in ARMS}
            for field in TAILS}
    return dict(quality={arm:quality_summary(by[arm]) for arm in ARMS}, metrics=metrics)


def forced_rates(rows, key):
    return np.array([sum(v[key] <= .01 for k, v in r['scores'].items()
                         if k.startswith('forced_')) / 5 for r in rows])


def difference(a, b):
    delta = np.asarray(a)-np.asarray(b)
    require(delta.shape == (12,), 'Expected twelve paired questions')
    chosen = np.random.default_rng(4116).integers(0, 12, size=(20000, 12))
    samples = delta[chosen].mean(axis=1)
    return dict(delta=float(delta.mean()), percentile95=np.quantile(samples, [.025, .975]).tolist())


def load_inputs(source, folder, arms):
    meta = json.loads((folder/'run.json').read_text())
    require(meta['data'] == base.FROZEN == hashlib.sha256(source.read_bytes()).hexdigest()
            and (meta['temp'], meta['top'], meta['threshold'], meta['limit'], meta['subblock'])
                == (.85, 64, .90, 192, 8)
            and meta['system'] == base.SYSTEM, 'Different B5 conditions')
    questions = [json.loads(line) for line in source.read_text().splitlines()]
    records = [json.loads(line) for line in (folder/'fast.jsonl').read_text().splitlines()]
    require(len(questions) == 12 and len(records) == 12*len(arms)
            and len(set(q['source'] for q in questions)) == 12, 'Wrong sample size')
    expected = [(q['source'], arm) for i, q in enumerate(questions)
                for arm in np.random.default_rng(9071+i).permutation(arms).tolist()]
    require(expected == [(r['source'], r['arm']) for r in records], 'Wrong order of questions or arms')
    return meta, questions, {a:[r for r in records if r['arm'] == a] for a in arms}


def compare(source, b5, by, result, tok):
    meta, inputs, controls = load_inputs(source, b5, base.ARMS)
    require(meta['models']['fast']['name'] == MODEL, 'Wrong B5 model')
    for rows in controls.values():
        for i, row in enumerate(rows):
            require(row['model'] == 'fast' and row['key'] == 3011 and row['seed'] == 58000+i
                    and tok.decode(row['ids']).strip().rstrip('\ufffd') == row['text']
                    and row['tokens'] == len(row['ids']), 'B5 source mismatch')
    matches = sum(d['ids'] == p['ids'] and d['text'] == p['text']
                  for d, p in zip(by['plain'], controls['plain']))
    out = dict(plain_matches=matches, gpu=meta['gpu'])
    if matches != 12:
        return out
    scorer = paired.Scorer(tok, base.KEY)
    clean = {a:[scorer.measure(r, q) for r, q in zip(rows, inputs)] for a, rows in controls.items()}
    aggregated = paired.summary([r for rows in clean.values() for r in rows])
    out.update(controls=aggregated, comparison={})
    baseline = aggregated['metrics']['0.01']['absolute']['forced']['tp']
    for arm in ARMS[1:]:
        data = result['metrics']['0.01']['p'][arm]
        quality = result['quality'][arm]
        plain = result['quality']['plain']
        cond = dict(nominal=data['clean']['detected'] >= 6,
                    change=data['forced']['detected'] >= 20,
                    gain=data['forced']['detected']-baseline >= 6, fluency=quality['complete'] >= 8,
                    completion=quality['complete'] >= plain['complete'] - 2,
                    answer=quality['answer'] >= plain['answer'] - 2)
        out['comparison'][arm] = dict(gates=cond, passed=all(cond.values()),
                                     forced_minus_absolute=difference(
                                         forced_rates(by[arm], 'p'),
                                         forced_rates(clean['absolute'], 'absolute')))
    return out


def run(models, source, folder, out, b5=None):
    tok = Tokenizer.from_file(str(models/'Qwen3-0.6B'/'tokenizer.json'))
    reader = base.reader(tok, 'absolute', 3011)
    meta, questions, rows = load_inputs(source, folder, ARMS)
    require(meta['revision'] == upstream.REVISION and meta['sha256'] == upstream.FILES
            and meta['n'] == 36 and meta['delta'] == 2 and meta['key'] == 3011
            and meta['ratio'] == .5 and meta['strategy'] == 'bidirectional'
            and meta['vocab'] == VOCAB and meta['table_bytes'] == VOCAB**2//8,
            'DMark profile mismatch')
    by = {a:[inspect_row(r, questions[i], i, reader) for i, r in enumerate(items)]
          for a, items in rows.items()}
    result = summarize(by)
    result['metadata'] = meta
    result['input_sha256'] = hashlib.sha256((folder/'fast.jsonl').read_bytes()).hexdigest()
    if b5:
        result['b5'] = compare(source, b5, by, result, tok)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('Audited', len(by)*len(questions), 'answers and', len(by)*len(questions)*25, 'scores')
    for arm in ARMS:
        m = result['metrics']['0.01']['p'][arm]
        print(arm, 'clean', m['clean']['detected'], 'forced', m['forced']['detected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('models', 'source', 'folder', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--b5', type=Path)
    run(**vars(parser.parse_args()))
