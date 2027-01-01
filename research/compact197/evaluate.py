"""Reproduce the preregistered held-out measurements. No raw phrases are written."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import astuple, dataclass
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import random
from statistics import median, mean
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from wassermark import meaning_alphabets as alpha
from wassermark import meaning_compact as codec
from wassermark import meaning_frame as frame
from . import corpus, train

SOURCE = '1bfd2f30d86c1ddff36a9b272a8b49fee06cdcea111451e0567a8ca567ad7362'
TABLE = '1fcb8f3596224a755620b7264ac8b6baf75192c02b3130e8de052ddd3f352577'
DEV = 'c9c4a23abc6ddbfb6643c0f84ce4e3aaa963ab6a96614e0f261cad582402a072'
TEST = '03f992803022689a219c95b52690fb78fd5154e17f1d7e83f9c7c624d0bfdf46'
BUDGET = (16, 24, 32, 40, 48, 64, 80)
PACKAGE = Path(codec.__file__).parent


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')
    return data


def standalone(cases, source, table):
    """Only decimal integers reach an isolated process with the two codec files."""
    with tempfile.TemporaryDirectory() as folder:
        zip_path = Path(folder) / 'independent.pyz'
        with ZipFile(zip_path, 'w', compression=ZIP_DEFLATED) as z:
            z.writestr('wassermark/__init__.py', b'')
            z.writestr('wassermark/meaning_compact.py', source)
            z.writestr('wassermark/meaning_compact.json', table)
            z.writestr('__main__.py', 'import json,sys\n'
                       'from wassermark.meaning_compact import unpack\n'
                       'for row in sys.stdin: print(json.dumps(unpack(int(row))))\n')
        p = subprocess.run([sys.executable, '-I', '-S', str(zip_path)],
                           input=''.join(f'{v}\n' for v, _ in cases), text=True,
                           check=True, stdout=subprocess.PIPE)
        assert [json.loads(row) for row in p.stdout.splitlines()] == [s for _, s in cases]
    return len(cases)


class Letters(codec._Model):
    """Always spell a non-numeric token, using a count-weighted letter model."""

    def word(self, box, prev, index):
        return box.symbol((0, 100, 101), int(index == 1))


def variant(model, text):
    try:
        box = codec._Interval()
        if model.transfer(box, text) != text:
            return None
    except codec._Invalid:
        return None
    v, b = box.code()
    assert model.transfer(codec._Interval(v | (0x1234ABCD << b))) == text
    return b


@dataclass
class Row:
    utf8: int
    current: int
    letters: int | None
    unigram: int | None
    compact: int | None
    combined: int


def base(text):
    basic = frame.serialize(text)[1]
    short = alpha.frame(text)
    return min(basic, short[1] - alpha.CHECK) if short else basic


def score(text, letter, uni, rng, independent=None):
    primary = codec.pack(text)
    if primary is not None:
        v, width = primary
        assert 1 <= width <= 80 and 0 <= v < (1 << width)
        for tail in (0, (1 << 512) - 1, rng.getrandbits(256)):
            assert codec.unpack(v | (tail << width)) == text
        if independent is not None:
            independent.append((v | (tail << width), text))
    else:
        width = None
    normal = base(text)
    return Row(8 * len(text.encode()), normal, variant(letter, text),
               variant(uni, text), width, 1 + min(normal, width or normal))


def describe(widths):
    sizes = [x if x is not None else float('inf') for x in widths]
    mid = median(sizes)
    return dict(median=None if mid == float('inf') else mid,
                mean_capped81=round(mean(min(81, v) for v in sizes), 3),
                fit={str(b): sum(v <= b for v in sizes) for b in BUDGET})


def stats(rows):
    return {'n': len(rows), **{
        name: describe([getattr(row, name) for row in rows]) for name in Row.__annotations__
    }}


def paired(a, b):
    rng = random.Random(197)
    cases = [[(r.current - r.combined, int(r.combined <= 32) - int(r.current <= 32))
              for r in group] for group in (a, b)]

    def estimate(data):
        gaps, diffs = zip(*data)
        return median(gaps), round(mean(diffs), 5)

    estimates = [estimate(rng.choices(cases[0], k=len(a)) + rng.choices(cases[1], k=len(b)))
                 for _ in range(2000)]
    samples = [sorted(col) for col in zip(*estimates)]
    return dict(statistics=['paired_bits_saved_median', 'paired_fit32_difference'],
                observed=estimate(cases[0] + cases[1]),
                bootstrap95=[[vals[50], vals[-51]] for vals in samples])


def evaluate(cc0, extra, sets, output):
    src = checked(PACKAGE / 'meaning_compact.py', SOURCE)
    table = checked(PACKAGE / 'meaning_compact.json', TABLE)
    dev = json.loads(checked(sets / 'dev.json', DEV))
    test = json.loads(checked(sets / 'test.json', TEST))
    chat = list(corpus.load(cc0, corpus.CC0))
    common = list(corpus.common_voice(extra))
    ids, forbidden = corpus.index(chain(chat, common))
    dev_keys = {corpus.normalized(s) for _, _, s in dev}
    keys = {corpus.normalized(s) for _, _, s in test}
    assert dev_keys.isdisjoint(keys) and (keys | dev_keys).isdisjoint(forbidden)
    assert not ids.intersection(i for _, i, _ in test + dev)
    assert (len(dev_keys), len(keys)) == (1250, 5000)
    assert Counter(n for n, _, _ in test) == Counter({j: 1000 for j in range(1, 6)})
    not_single = {k[0] for k in forbidden | dev_keys if len(k) == 1}
    del forbidden, dev_keys, keys
    model = codec._model()
    uni = codec._Model(json.loads(table))
    uni.next = {}
    letters = Letters(train.train(chain(chat, chat, common), char_weights=True))
    rng = random.Random(197)
    independent = []
    actual = {k: [] for k in range(1, 6)}
    plain = {k: [] for k in range(1, 6)}
    frequencies = Counter()
    unseen = []
    nwords = vocab = 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'lengths.csv').open('w', encoding='utf8', newline='') as fp:
        csvout = csv.writer(fp, lineterminator='\n')
        csvout.writerow(['tokens', 'tatoeba_id', *Row.__annotations__])
        for n, id_, s in test:
            row = score(s, letters, uni, rng, independent)
            csvout.writerow([n, id_, *astuple(row)])
            actual[n].append(row)
            tokens = codec._TOKEN.findall(s.lower())
            p = ' '.join(tokens)
            plain[n].append(score(p, letters, uni, rng))
            if n == 1 and len(tokens) == 1 and tokens[0] not in model.ids:
                unseen.append(row)
            for w in tokens:
                if w.isdigit():
                    continue
                nwords += 1
                vocab += int(w in model.ids)
                if w.replace('ё', 'е') not in not_single:
                    frequencies[w] += 1
    common_words = sorted(frequencies, key=lambda x: (-frequencies[x], x))[:200]
    top = [score(w, letters, uni, rng) for w in common_words]
    rng = random.Random(197)
    random_hits = sum(codec.unpack(rng.getrandbits(128)) is not None for _ in range(10000))
    report = dict(train_digests=[corpus.CC0, corpus.COMMON], dev_sha256=DEV,
                  test_sha256=TEST, table_sha256=TABLE, code_sha256=SOURCE,
                  isolated_successes=standalone(independent, src, table),
                  tokens_in_lexicon=[vocab, nwords],
                  natural={n: stats(a) for n, a in actual.items()},
                  total=stats([r for a in actual.values() for r in a]),
                  lower_space={n: stats(a) for n, a in plain.items()},
                  top200=stats(top), top200_lexicon=sum(w in model.ids for w in common_words),
                  unseen_one=stats(unseen), two_three=paired(actual[2], actual[3]),
                  uniform128=[random_hits, 10000])
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cc0', type=Path)
    cli.add_argument('common', type=Path)
    cli.add_argument('sets', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    res = evaluate(args.cc0, args.common, args.sets, args.output)
    print('Isolated reader:', res['isolated_successes'])
    print('Paired comparison:', res['two_three'])
    print('Uniform input:', res['uniform128'])
