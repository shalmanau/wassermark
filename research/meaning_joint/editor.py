"""Research-only S89-E article deltas. Provenance and licence in EDITOR_PLAN.md."""
import argparse
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from research.meaning_prior.prepare import N, load_corpus
from wassermark.abstract_code import split
from .prepare import tidy

IDS = ('ru-2382', 'ru-3029', 'ru-3546', 'ru-3633')
EDITS = Path(__file__).with_name('editor.json')


def patch(old, new):
    """Delta on words split by spaces, with source offsets."""
    a, b = old.split(), new.split()
    return [[i, j, ' '.join(b[k:m])] for op, i, j, k, m in
            SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != 'equal']


def apply(old, changes):
    tokens = old.split()
    for i, j, new in reversed(changes):
        tokens[i:j] = new.split()
    return ' '.join(tokens)


def check(doc, rows):
    source = list(map(tidy, doc['sentences']))
    assert len(rows) == N
    assert split(' '.join(source)) == source
    for i, group in enumerate(rows):
        assert len(group) <= 3 and len(set(group)) == len(group)
        for text in group:
            assert text and text != source[i] and text == tidy(text)
            assert all(c.isprintable() and unicodedata.category(c) != 'Cf' for c in text)
            assert all(q in text for q in re.findall('«[^»]+»', source[i]))
            current = source.copy()
            current[i] = text
            if split(' '.join(current)) != current:
                raise ValueError(f"{doc['id']}, {i+1} broke sentence boundaries")
            if i:
                for prior in rows[i-1]:
                    current[i-1] = prior
                    assert split(' '.join(current)) == current


def unpack(docs, data=None):
    if data is None:
        data = json.loads(EDITS.read_text())
    rows = {}
    for d in docs:
        if d['id'] in IDS:
            doc = [[apply(tidy(d['sentences'][i]), ps) for ps in group]
                   for i, group in enumerate(data[d['id']])]
            check(d, doc)
            rows[d['id']] = doc
    assert tuple(rows) == IDS
    return rows


def pack(docs, folder):
    data = {}
    expected = {}
    for d in docs:
        key = d['id']
        if key in IDS:
            rows = [[] if s == '-' else s.split('|')
                    for s in (folder / f'{key}.txt').read_text().splitlines()]
            expected[key] = rows
            data[key] = [[patch(tidy(d['sentences'][i]), text) for text in group]
                         for i, group in enumerate(rows)]
    assert unpack(docs, data) == expected
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--pack', type=Path, help='Local draft folder, only when authoring new patches')
    args = parser.parse_args()
    docs = load_corpus(args.corpus)
    if args.pack:
        payload = pack(docs, args.pack)
        raw = '{\n'+',\n'.join('  "'+k+'": [\n'+',\n'.join('    '+json.dumps(g, ensure_ascii=False)
                                                            for g in groups)+'\n  ]'
                                  for k, groups in payload.items())+'\n}\n'
        EDITS.write_text(raw)
    for code, rows in unpack(docs).items():
        print(code, sum(map(len, rows)))
    print('editor.json', hashlib.sha256(EDITS.read_bytes()).hexdigest())
