"""Blind extraction of a four-bit message from a complete article, per PLAN.md."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from wassermark.abstract_code import split
from wassermark.minilm import MiniLM
from .prepare import N, load_corpus

SEEDS = (2027, 2039, 2053)
BOOK = np.array([[(v & i).bit_count() % 2 for i in range(1, N+1)] for v in range(16)])
GROUPS = {'full': 'cem', 'plain': 'cem', 'char': 'c', 'shape': 'e', 'vector': 'm'}
LETTERS = re.compile(r'\w+', re.UNICODE)


def normal(s):
    return ' '.join(s.split())


def shape(s):
    words = LETTERS.findall(s)
    lengths = [len(w) for w in words]
    return [
        np.log1p(len(s)), np.log1p(len(words)), len(set(words)) / max(1, len(words)),
        sum(lengths) / max(1, len(words)), max(lengths, default=0),
        sum(c.isdigit() for c in s), sum(c.isupper() for c in s),
        sum(len(w) <= 3 for w in words) / max(1, len(words)),
        sum(not (c.isalnum() or c.isspace()) for c in s),
        *[sum(c in chars for c in s) for chars in (',', '.', ':;', '-–—', '!?', '«»"“”', '()')],
    ]


def rows_for(d, mt, para=None):
    """Corpus iterator for a document. Only the sender sees pairings."""
    for original, alt, tr in zip(d['sentences'][:N], d['rephrase'][:N], d['mt'][:N], strict=True):
        row = dict(clean=(original, alt), mt=(tr, mt[alt]))
        if para is not None:
            row['para'] = (alt, para[alt])
        yield {k: tuple(map(normal, pair)) for k, pair in row.items()}


def build_readers(train, vector):
    """Fit on training articles only. No test corpus or label metadata in a reader."""
    readers = {}
    for name, group in GROUPS.items():
        data = [s for row in train for k in (('clean',) if name == 'plain' else ('clean', 'mt'))
                for s in row[k]]
        labels = [1, 0] * (len(data)//2)
        transforms = []
        if 'c' in group:
            transforms.append(TfidfVectorizer(analyzer='char', ngram_range=(2, 4)).fit(data).transform)
        if 'e' in group:
            scale = StandardScaler().fit([shape(s) for s in data])
            transforms.append(lambda batch, scale=scale: scale.transform([shape(s) for s in batch]))
        if 'm' in group:
            transforms.append(lambda batch: np.stack([vector(s) for s in batch]))

        def features(batch, transforms=transforms):
            return sparse.hstack([sparse.csr_matrix(fn(batch)) for fn in transforms], format='csr')
        model = LogisticRegression(C=1, max_iter=500).fit(features(data), labels)

        @lru_cache(maxsize=None)
        def classify(text, model=model, features=features):
            return int(model.predict(features([text]))[0])

        readers[name] = lambda s, pos, classify=classify: classify(s)
    return readers


def lookup_train(docs, mt, second):
    train, test, heldout = [], [], set()
    for d in docs:
        lang = d['lang']
        rows = list(rows_for(d, mt[lang], second.get(lang) if not d['train'] else None))
        if d['train']:
            train.extend(rows)
        else:
            test.append((d, rows))
            for k in ('sentences', 'mt', 'rephrase'):
                heldout.update(normal(s).casefold() for s in d[k])
            heldout.update(s.casefold() for row in rows for pair in row.values() for s in pair)
    train = [row for row in train if all(s.casefold() not in heldout
                                        for pair in row.values() for s in pair)]
    assert not heldout.intersection(s.casefold() for row in train for pair in row.values() for s in pair)
    return train, test


def policy(doc, row, i, vector):
    a, b = row['clean']
    altered = [normal(s) for s in doc['sentences']]
    altered[i] = b
    free = bool(b and a != b and len(split(b)) == 1 and split(' '.join(altered)) == altered)
    guarded = (free and re.findall(r'\d+', a) == re.findall(r'\d+', b)
               and float(vector(a) @ vector(b)) >= .85)
    return guarded, free


def nearest(bits, code):
    if len(bits) != N:
        return None
    diff = np.count_nonzero(code != np.asarray(bits), axis=1)
    best = np.flatnonzero(diff == diff.min())
    return int(best[0]) if len(best) == 1 else None


def read(text, classify, code):
    """Blind read. The only document argument is the received string."""
    return nearest([classify(s, i) for i, s in enumerate(split(text)[:N])], code)


def choose(originals, alternatives, allowed, target):
    return [int(ok and a != bit and b == bit)
            for a, b, ok, bit in zip(originals, alternatives, allowed, target, strict=True)]


def score(doc, rows, allowed, method, code, example):
    stats = Counter()
    clean = [tuple(method(s, i) for s in row['clean']) for i, row in enumerate(rows)]
    for i, (row, ok, pair) in enumerate(zip(rows, allowed, clean, strict=True)):
        if ok and pair[0] != pair[1]:
            stats['writable'] += 1
            if tuple(method(s, i) for s in row['mt']) == pair:
                stats['stable'] += 1
    original, alternative = zip(*clean, strict=True)
    tails = {'clean': doc['sentences'][N:], 'mt': doc['mt'][N:], 'para': doc['rephrase'][N:]}
    for value, target in enumerate(code):
        selected = choose(original, alternative, allowed, target)
        stats['changes'] += sum(selected)
        if any(selected) and example is not None and doc['id'] not in example:
            i = selected.index(1)
            example[doc['id']] = dict(value=value, pos=i+1, pair=rows[i]['clean'])
        answer = {}
        for attack in rows[0]:
            units = [row[attack][use] for row, use in zip(rows, selected, strict=True)]
            text = ' '.join(units + tails[attack])
            hit = read(text, method, code)
            stats[attack + '_abstain'] += int(hit is None)
            stats[attack] += int(hit == value)
            answer[attack] = hit
        stats['joint'] += int(answer['clean'] == value and answer['mt'] == value)
        stats['all'] += int(all(x == value for x in answer.values()))
    if stats['changes'] == 0:
        assert stats['clean'] <= 1
    return dict(stats)


def paired(records):
    rng = np.random.default_rng(87)
    samples = []
    for lang in ('ru', 'en'):
        vals = [d['guarded']['full']['joint']-d['guarded']['rp']['joint']
                for d in records if d['id'].startswith(lang)]
        samples.append(rng.choice(vals, (5000, len(vals))).mean(1)/48)
    return np.quantile(np.mean(samples, axis=0), [.025, .975]).round(5).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('encoder', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = load_corpus(args.corpus)
    mt, second, info = {}, {}, {}
    for kind, table in [('mt', mt), ('rephrase', second)]:
        for lang in ('ru', 'en'):
            path = args.cache / f'{lang}-{kind}.json'
            raw = json.loads(path.read_bytes())
            table[lang] = raw.pop('data')
            digest = hashlib.sha256(json.dumps(table[lang], sort_keys=True).encode()).hexdigest()
            info[path.stem] = dict(raw, count=len(table[lang]), sha256=digest)
    train, test = lookup_train(docs, mt, second)
    print(len(train), 'training pairs, test articles', [d['id'] for d, _ in test], flush=True)
    vector = lru_cache(maxsize=None)(MiniLM(args.encoder).encode)
    readers = build_readers(train, vector)
    examples, records = {}, []
    for doc, rows in test:
        policies = list(zip(*(policy(doc, row, i, vector) for i, row in enumerate(rows)), strict=True))
        record = dict(id=doc['id'])
        for name, allowed in zip(('guarded', 'free'), policies, strict=True):
            totals = {k: Counter() for k in [*readers, 'rp']}
            for seed in SEEDS:
                mask = np.random.default_rng(seed).integers(0, 2, N)
                code = BOOK ^ mask
                hyperplanes = np.random.default_rng([seed, 87]).normal(size=(N, 384))
                rp = lambda s, i: int(vector(s) @ hyperplanes[i] >= 0)
                for key, method in {**readers, 'rp': rp}.items():
                    sample = examples if (name, key) == ('guarded', 'full') else None
                    totals[key].update(score(doc, rows, allowed, method, code, sample))
            record[name] = dict(**totals, eligible=sum(allowed))
        records.append(record)
        print(doc['id'], round(time.perf_counter()-start, 1), flush=True)
    report = dict(train_ids=[d['id'] for d in docs if d['train']], train_pairs=len(train),
                  excluded_pairs=180-len(train), paired_difference_interval=paired(records),
                  articles=records, cache=info, vectors=vector.cache_info().currsize,
                  versions={m:version(m) for m in ['torch', 'transformers', 'onnxruntime',
                                                   'numpy', 'scipy', 'scikit-learn']},
                  seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (args.cache/'examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
