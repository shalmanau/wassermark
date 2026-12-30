"""Rebuild the fixed S100 pairs from the public S84 corpus and character edits."""
import argparse
import hashlib
import json
from pathlib import Path

from .records import PROJECT, checksum, text_rows


def replacement(x, y):
    """Minimal splice using maximal common prefix, then maximal common suffix."""
    assert x != y
    start = 0
    while start < min(len(x), len(y)) and x[start] == y[start]:
        start += 1
    end, other = len(x), len(y)
    while end > start and other > start and x[end-1] == y[other-1]:
        end -= 1
        other -= 1
    return start, end, y[start:other]


def digest(rows):
    encoded = [[r[f] for f in ('id', 'doc', 'i', 's', 't')] for r in rows]
    return hashlib.sha256(json.dumps(encoded, ensure_ascii=False).encode()).hexdigest()


def create(work, corpus, output):
    rows = text_rows(work)
    data = dict(corpus_sha256=checksum(corpus), pairs_sha256=digest(rows),
                edits=[[r['id'], *replacement(r['s'], r['t'])] for r in rows])
    assert restore(corpus, data) == rows
    output.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')


def restore(corpus, data=None):
    if data is None:
        data = json.loads((PROJECT / 'edits.json').read_text())
    if checksum(corpus) != data['corpus_sha256']:
        raise ValueError('Expected the frozen S84 corpus.json')
    docs = {r['id']: r['sentences'] for r in json.loads(corpus.read_text())}
    controls = json.loads((PROJECT / 'controls.json').read_text())['rows']
    rows = []
    for r, (number, start, end, insert) in zip(controls, data['edits'], strict=True):
        assert number == r['id']
        s = docs[r['doc']][r['i']]
        assert 0 <= start <= end <= len(s)
        t = s[:start] + insert + s[end:]
        rows.append(dict(id=number, doc=r['doc'], i=r['i'], s=s, t=t, kind='lex'))
    assert digest(rows) == data['pairs_sha256']
    return rows


def review(corpus, output, repeat=None, traces=None):
    from .audit import recover
    from .blind import anonymize, digest as review_digest
    from .local import measure

    original = json.loads((PROJECT / 'scores.json').read_text())
    controls = json.loads((PROJECT / 'controls.json').read_text())
    rows = recover(original, controls)
    for r in restore(corpus):
        # The blind selection requires the two control rankings only.
        row = rows[r['id']]
        row.update(r)
        del row['same'], row['smooth']
    pairs, _ = anonymize(rows)
    checksum_pairs = review_digest(pairs)
    assert checksum_pairs == json.loads((PROJECT / 'ratings.json').read_text())['sha256']
    data = [f"{n:02d} A {a}\n   B {b}" for n, (a, b) in enumerate(pairs, 1)]
    output.write_text('\n'.join(data) + '\n')
    print('Restored', len(rows), 'pairs and', len(pairs), 'review items', checksum_pairs)
    if repeat:
        regenerated = json.loads(repeat.read_text())
        for field in ('model.bin', 'shared_vocabulary.json', 'config.json', 'source.spm', 'target.spm'):
            assert regenerated['inputs'][field] == original['inputs'][field]
        assert regenerated['inputs']['s84'] == checksum(corpus)
        assert regenerated['inputs']['edits'] == checksum(PROJECT / 'edits.json')
        for field in ('metadata', 'rows', 'corpus'):
            assert regenerated[field] == original[field], field
        print('Matched generation digest and all four scores on every pair')
        if traces:
            observed = measure(regenerated, regenerated, json.loads(traces.read_text()))
            expected = json.loads((PROJECT / 'local_scores.json').read_text())
            assert checksum(traces) == expected['traces']
            assert observed == expected['rows']
            print('Matched per-token scores and S100-L aggregates')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pack = sub.add_parser('create')
    pack.add_argument('work', type=Path)
    pack.add_argument('corpus', type=Path)
    pack.add_argument('output', type=Path)
    check = sub.add_parser('review')
    check.add_argument('corpus', type=Path)
    check.add_argument('output', type=Path)
    check.add_argument('--repeat', type=Path)
    check.add_argument('--traces', type=Path)
    args = parser.parse_args()
    if args.command == 'create':
        create(args.work, args.corpus, args.output)
    else:
        if args.traces and not args.repeat:
            parser.error('--traces requires --repeat')
        review(args.corpus, args.output, args.repeat, args.traces)


if __name__ == '__main__':
    main()
