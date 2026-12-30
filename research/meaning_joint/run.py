"""Measure S89 and S89-E with a decoder called on each final string."""
import argparse
from collections import Counter
from functools import lru_cache, reduce
import hashlib
from importlib.metadata import version
import json
from operator import xor
from pathlib import Path
import time

from research.meaning_prior.pilot import normal, policy
from research.meaning_prior.prepare import N, load_corpus
from wassermark.abstract_code import split
from wassermark.minilm import MiniLM
from .codec import (CHECKS, SEEDS, Reader, choices, distance, offset,
                    signature, solve, words)
from .editor import EDITS, unpack
from .editor_prepare import FROZEN
from .prepare import tidy

HERE = Path(__file__).parent
CHANNELS = ('clean', 'mt', 'beam', 'back', 'para', 'de')
METHODS = {'source': ('clean',), 'pair': ('clean', 'mt'),
           'triple': ('clean', 'mt', 'para'), 'pairbeam': ('clean', 'mt', 'beam')}
HEX = '0123456789abcdef'


def load_maps(base, extra=None):
    """Deduplicate by exact input string within language, never by position."""
    metadata, maps = {}, {}
    for folder in ([base, extra] if extra else [base]):
        for lang in (['ru'] if extra else ['ru', 'en']):
            paths = ['mt', 'beam', 'back', 'rephrase', 'de']
            for task in paths:
                name = f'{lang}-{task}'
                record = json.loads((folder / f'{name}.json').read_text())
                table = record.pop('data')
                digest = hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
                key = ('editor/' if folder == extra else 'joint/') + name
                metadata[key] = dict(record, count=len(table), sha256=digest)
                lookup = maps.setdefault(lang, {}).setdefault(task, {})
                for source, output in table.items():
                    if lookup.setdefault(source, output) != output:
                        raise ValueError(f'Inconsistent cached transform for {name}')
    return maps, metadata


def versions(text, lang, table):
    """Single exact phrase in. No document, position, flags, key, or payload."""
    mt = table['mt'][text]
    return dict(clean=text, mt=mt, beam=table['beam'][text], back=table['back'][mt],
                para=table['rephrase'][text], de=table['de'][mt if lang == 'ru' else text])


def auto_groups(d, vector, rating):
    """Use M87 admission on its original input, before the S89 formatting rule."""
    facts, language = set(rating['facts']), set(rating['language'])
    assert len(rating['reasons']) == N
    groups = {k: [] for k in ('guarded', 'free', 'vetted')}
    for i in range(N):
        a, b = normal(d['sentences'][i]), normal(d['rephrase'][i])
        guarded, free = policy(d, {'clean':(a, b)}, i, vector)
        for key, keep in [('guarded', guarded), ('free', free),
                          ('vetted', guarded and i+1 in facts & language)]:
            groups[key].append([tidy(a), tidy(b)] if keep else [tidy(a)])
    return groups, facts, language


def summarize_pool(groups, tails, table):
    originals = [row[0] for row in groups] + list(tails)
    alternatives = [(row[0], b) for row in groups for b in row[1:]]
    counts = dict(originals=len(originals),
                  original_para_copies=sum(s == tidy(table[s]['para']) for s in originals),
                  alternative_para_copies=sum(t == tidy(table[t]['para']) for _, t in alternatives),
                  identical_after_tidy=sum(s == t for s, t in alternatives),
                  same_words=sum(Counter(words(a)) == Counter(words(b)) for a, b in alternatives),
                  same_mt=sum(table[a]['mt'] == table[b]['mt'] for a, b in alternatives))
    counts['positions'] = [i+1 for i, row in enumerate(groups) if len(row) > 1]
    counts['alternatives'] = len(alternatives)
    return counts


def features(groups, tail, table, seed):
    @lru_cache(maxsize=None)
    def score(s):
        return {ch:signature(words(out), seed) for ch, out in table[s].items()}

    source = [r[0] for r in groups] + tail
    base = {ch:reduce(xor, (score(s)[ch] for s in source), 0) for ch in CHANNELS}
    changes = [[({ch:score(s)[ch] ^ score(row[0])[ch] for ch in CHANNELS},
                 distance(words(row[0]), words(s))) for s in row] for row in groups]
    return base, changes


def selected(groups, tail, mask):
    return [row[j] for row, j in zip(groups, choices(mask), strict=True)] + tail


def trial(groups, tail, table, good, use_editor):
    """Only final strings are passed to Reader. Algebra checks each positive read."""
    @lru_cache(maxsize=None)
    def render(mask):
        pieces = selected(groups, tail, mask)
        text = ' '.join(pieces)
        actual = split(text)
        if actual != pieces:
            return dict(clean=text)
        return {ch:' '.join(table[s][ch] for s in actual) for ch in CHANNELS}

    reordered = {(i, j) for i, row in enumerate(groups) for j, text in enumerate(row)
                 if j and Counter(words(text)) == Counter(words(row[0]))}
    rows = []
    for seed in SEEDS:
        base, changes = features(groups, tail, table, seed)
        for k in CHECKS:
            reader = lru_cache(maxsize=None)(Reader(seed, k))
            for method, views in METHODS.items():
                if method == 'pairbeam' and not use_editor:
                    continue
                result = solve(base, changes, seed, k, views)
                edits = total_dist = unchanged = order_only = order_effect = 0
                trace = {ch:[] for ch in CHANNELS}
                quality = []
                for value, mask in enumerate(result['masks']):
                    if mask < 0:
                        quality.append('-')
                        for status in trace.values():
                            status.append('-')
                        continue
                    indices = choices(mask)
                    changed = {i+1 for i, j in enumerate(indices) if j}
                    quality.append('+' if changed <= good else 'x')
                    edits += len(changed)
                    for i, j in enumerate(indices):
                        if (i, j) in reordered:
                            order_only += 1
                            order_effect += int(bool(changes[i][j][0]['mt'] & ((1 << (4+k))-1)))
                    total_dist += sum(changes[i][j][1] for i, j in enumerate(indices))
                    output = render(mask)
                    unchanged += int(output['clean'] == render(0)['clean'])
                    for ch in CHANNELS:
                        if ch not in output:
                            trace[ch].append('!')
                            continue
                        value_read = reader(output[ch])
                        trace[ch].append('.' if value_read is None else HEX[value_read])
                        expected = (base[ch] ^ offset(seed) ^
                                    reduce(xor, (changes[i][j][0][ch] for i, j in enumerate(indices)), 0))
                        expected &= (1 << (4+k))-1
                        if ch in views:
                            assert expected == value
                        # All measured texts must have non-degenerate word support.
                        assert value_read == (expected if expected < 16 else None)
                rows.append(dict(seed=seed, check=k, method=method, **result,
                                 edits=edits, distance=total_dist, unchanged=unchanged,
                                 order_only=order_only, order_effect=order_effect,
                                 quality=''.join(quality), trace={ch:''.join(s) for ch,s in trace.items()}))
    render.cache_clear()
    return rows


def article(doc, maps, vector=None, rating=None, edits=None):
    source = list(map(tidy, doc['sentences']))
    tail = source[N:]
    if edits is None:
        pools, facts, language = auto_groups(doc, vector, rating)
        metadata = dict(facts=sorted(facts), language=sorted(language))
    else:
        pools = {p:[[source[i]] + row[:count] for i, row in enumerate(edits)]
                 for p, count in [('first', 1), ('full', 3)]}
        facts = language = set(range(1, N+1))
        metadata = {}
    texts = set(source)
    texts.update(t for rows in pools.values() for g in rows for t in g)
    table = {s:versions(s, doc['lang'], maps) for s in texts}
    output = dict(id=doc['id'], lang=doc['lang'], words=len(words(' '.join(source))),
                  source_split_ok=(split(' '.join(source)) == source), pools={}, **metadata)
    for p, groups in pools.items():
        good = facts & language
        output['pools'][p] = dict(summary=summarize_pool(groups, tail, table),
                                  records=trial(groups, tail, table, good, edits is not None))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('joint', type=Path)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--encoder', type=Path)
    modes.add_argument('--editor', type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = load_corpus(args.corpus)
    maps, metadata = load_maps(args.joint, args.editor)
    vector = ratings = edits = None
    if args.editor:
        if hashlib.sha256(EDITS.read_bytes()).hexdigest() != FROZEN:
            raise ValueError('Different S89-E article deltas')
        edits = unpack(docs)
    else:
        ratings = json.loads((HERE/'ratings.json').read_text())
        vector = lru_cache(maxsize=None)(MiniLM(args.encoder).encode)
    articles = []
    for doc in docs:
        code = doc['id']
        if doc['train'] or (args.editor and code not in edits):
            continue
        result = article(doc, maps[doc['lang']], vector, ratings[code] if ratings else None,
                         edits[code] if edits else None)
        articles.append(result)
        print(code, round(time.perf_counter()-start, 2), round(time.process_time()-cpu, 2), flush=True)
    assert len(articles) == (4 if args.editor else 12)
    output = dict(articles=articles, cache=metadata, seconds=time.perf_counter()-start,
                  cpu_seconds=time.process_time()-cpu,
                  versions={m:version(m) for m in ['numpy', 'torch', 'transformers', 'onnxruntime']})
    args.output.write_text(json.dumps(output, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
