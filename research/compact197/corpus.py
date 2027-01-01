"""Train, development and hold-out streams. Source files are never modified."""
from __future__ import annotations

import argparse
import bz2
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize

CC0 = '4ad09c5a2e111966483264a45a9f674bb04a652e887a5fc2c1dfe03ce2f22f56'
COMMON = 'e0869a008310c452f63fd02e4d52f8abc58df2de73e558c486719161e3ad1b87'
FULL = '9cc6f191921d070eabb2b8d3f72d34bee9f20d7a63652c60d37597c83dad376b'
SPLIT_KEY = b'ru-compact-197/'
RUSSIAN = re.compile('[а-яёА-ЯЁ]')
WORDS = re.compile(r'[^\W_]+')


def load(path: Path, digest: str):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Snapshot mismatch: expected {digest} at {path}')
    with bz2.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            id_, lang, text, *_ = line.rstrip('\r\n').split('\t')
            if lang != 'rus':
                raise ValueError('Not a Russian export')
            yield int(id_), text


def common_voice(path):
    if sha256(path.read_bytes()).hexdigest() != COMMON:
        raise ValueError(f'Common Voice snapshot mismatch: {path}')
    with path.open(encoding='utf8') as stream:
        for i, line in enumerate(stream, 1):
            yield -i, line.rstrip('\r\n')


def normalized(text: str):
    return tuple(WORDS.findall(normalize('NFKC', text).casefold().replace('ё', 'е')))


def index(cc0):
    ids, phrases = set(), set()
    for id_, text in cc0:
        ids.add(id_)
        seq = normalized(text)
        if len(seq) == 1:
            phrases.add(seq)
        for k in range(2, 6):
            phrases.update(seq[i:i + k] for i in range(len(seq) - k + 1))
    return ids, phrases


def split(cc0: Path, main: Path, extra: Path | None = None):
    ids, exclude = index(load(cc0, CC0))
    if extra:
        extra_ids, other = index(common_voice(extra))
        ids.update(extra_ids)
        exclude.update(other)
        del extra_ids, other
    selection = {k: {} for k in range(1, 6)}
    for id_, text in load(main, FULL):
        if id_ in ids or len(text.encode()) > 96 or not RUSSIAN.search(text):
            continue
        key = normalized(text)
        n = len(key)
        if n not in selection or key in exclude:
            continue
        # The earliest ID is the same even if TSV order changes.
        if key not in selection[n] or id_ < selection[n][key][0]:
            selection[n][key] = id_, text

    def priority(key):
        return sha256(SPLIT_KEY + ' '.join(key).encode()).digest()

    dev, test, total = [], [], {}
    for n, items in selection.items():
        total[n] = len(items)
        keys = sorted(items, key=priority)
        stop = min(250, len(keys) // 5)
        dev.extend([n, *items[key]] for key in keys[:stop])
        test.extend([n, *items[key]] for key in keys[stop:stop + 1000])
    all_keys = {normalized(row[2]) for row in dev + test}
    assert len(all_keys) == len(dev) + len(test) and all_keys.isdisjoint(exclude)
    return dict(train_ids=len(ids), forbidden_ngrams=len(exclude),
                eligible=total, dev=dev, test=test)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cc0', type=Path)
    p.add_argument('full', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--common', type=Path)
    args = p.parse_args()
    parts = split(args.cc0, args.full, args.common)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ('dev', 'test'):
        rows = parts.pop(name)
        data = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()
        (args.output / (name + '.json')).write_bytes(data)
        parts[name] = dict(n=len(rows), sha256=sha256(data).hexdigest())
    print(json.dumps(parts, indent=2))
