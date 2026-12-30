"""Diagnostic matched comparisons of successful joint transmissions, DRIFT_PLAN.md."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from research.meaning_prior.prepare import N, load_corpus
from wassermark.abstract_code import split
from .codec import Reader, words
from .editor import unpack
from .prepare import tidy
from .run import HEX, load_maps, selected, versions


@lru_cache(maxsize=16384)
def bag(s):
    return Counter(words(s))


def compare(a, b, reader, value):
    before, after = ' '.join(a), ' '.join(b)
    assert reader(before) == value
    old, new = Counter(words(before)), Counter(words(after))
    denominator = sum(old.values()) + sum(new.values())
    diff = sum(v % 2 for c in (old-new, new-old) for v in c.values())
    hit = int(reader(after) == value)
    if not diff:
        assert hit
    return dict(n=1, same_text=int(before==after), same_bag=int(old==new), same_odd=int(not diff),
                exact=hit, exact_different_odd=int(hit and diff > 0),
                overlap=2*sum((old & new).values()) / denominator, odd_difference=diff,
                changed=sum(bag(x)!=bag(y) for x,y in zip(a,b, strict=True)), length=len(a),
                exact_phrases=sum(x==y for x,y in zip(a,b, strict=True)),
                tail_hits=int(reader(' '.join(a[:N]+b[N:]))==value),
                prefix_hits=int(reader(' '.join(b[:N]+a[N:]))==value))


def audit(article, doc, table, editor=None):
    use_editor = editor is not None
    pool = article['pools']['full' if use_editor else 'guarded']
    active = set(pool['summary']['positions'])
    k = 7 if use_editor else 0
    source = list(map(tidy, doc['sentences']))
    rows = [[s]+(editor[i] if use_editor else [tidy(doc['rephrase'][i])] if i+1 in active else [])
            for i, s in enumerate(source[:N])]
    stats = {kind: Counter() for kind in ('beam', 'back', 'para')}
    skipped = 0
    for r in pool['records']:
        if r['check'] != k or r['method'] != 'pair':
            continue
        reader = Reader(r['seed'], k)
        for value, code in enumerate(r['masks']):
            if code < 0:
                continue
            if r['trace']['mt'][value] != HEX[value]:
                skipped += 1
                continue
            chosen = selected(rows, source[N:], code)
            actual = split(' '.join(chosen))
            assert actual == chosen
            data = [versions(s, doc['lang'], table) for s in actual]
            for kind in stats:
                reference = 'mt' if kind == 'beam' else 'clean'
                pair = compare([x[reference] for x in data], [x[kind] for x in data], reader, value)
                assert bool(pair['exact']) == (r['trace'][kind][value] == HEX[value])
                stats[kind].update(pair)
    return dict(id=doc['id'], skipped=skipped, scores=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('joint', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--editor', type=Path)
    args = parser.parse_args()
    maps, _ = load_maps(args.joint, args.editor)
    docs = load_corpus(args.corpus)
    edits = unpack(docs) if args.editor else {}
    lookup = {d['id']:d for d in docs}
    rows = [audit(d, lookup[d['id']], maps[d['lang']], edits.get(d['id']))
            for d in json.loads(args.report.read_text())['articles']]
    total = {ch:Counter() for ch in ('beam','back','para')}
    for row in rows:
        for ch, scores in row['scores'].items():
            total[ch].update(scores)
    print(json.dumps(dict(total=total, articles=rows), indent=2))


if __name__ == '__main__':
    main()
