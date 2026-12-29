"""Measure available editorial choices and actual reversible combinations."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import re
from time import process_time

from wassermark.lexical import lexical_slots
from wassermark.prose_variants import apply, collect, read, VariantError
from wassermark.wordcode import words

HERE = Path(__file__).parent
MARKERS = re.compile(r'\d+|\b[А-ЯЁ][а-яё]*[а-яё](?:ов|ев|ина|ова|ева|ин|ский|ская)\b')


def identifiers(text):
    # A name may move past a time phrase. Names and numbers are checked
    # independently, retaining the relative order within either sequence.
    parts = MARKERS.findall(text)
    return ([x for x in parts if x.isdigit()], [x for x in parts if not x.isdigit()])


def schedules(slots, seed):
    radices = tuple(len(s.variants) for s in slots)
    current = tuple(s.current for s in slots)
    total = math.prod(radices)
    if total <= 256:
        return set(product(*(range(n) for n in radices)))
    tests = {current, tuple(0 for n in radices), tuple(n-1 for n in radices)}
    for i, n in enumerate(radices):
        for j in range(n):
            tests.add((*current[:i], j, *current[i+1:]))
    rng = random.Random(seed)
    tests.update(tuple(rng.randrange(n) for n in radices) for _ in range(256))
    return tests


def check(row):
    text = row['text']
    slots = collect(text)
    radices = [len(s.variants) for s in slots]
    no_order = [len(s.variants)//2 if s.family=='when_subject' else len(s.variants) for s in slots]
    baselines = [len(s.choices) for s in lexical_slots(text)]
    probes = schedules(slots, 51021 + row['id'])
    refused, bad, rendered = [], [], set()
    for test in sorted(probes):
        try:
            output = apply(text, test)
        except VariantError:
            refused.append(test)
            continue
        if (read(output) != list(zip(test, radices, strict=True))
            or apply(output, [s.current for s in slots]) != text
            or identifiers(output) != identifiers(text)):
            bad.append(test)
        rendered.add(tuple(words(output)))
    return dict(id=row['id'], kind=row.get('kind','external'), words=len(text.split()),
                radices=radices, families=[s.family for s in slots],
                lexical=math.prod(baselines).bit_length()-1,
                order_disabled=math.prod(no_order).bit_length()-1,
                total=math.prod(radices), bits=math.prod(radices).bit_length()-1,
                probes=len(probes), refused=len(refused), errors=len(bad),
                collisions=len(probes)-len(refused)-len(rendered))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE/'first.json')
    args = parser.parse_args()
    t = process_time()
    hold = (HERE/'withheld.json').read_bytes()
    if hashlib.sha256(hold).hexdigest() != 'e2095b4845c06a63271fec8e0d369f165a148bb87f6913e42bffad82292481f6':
        raise ValueError('Different holdout')
    rows = json.loads(hold) + json.loads((HERE/'development.json').read_text())
    result = [check(r) for r in rows]
    print([(r['id'],r['lexical'],r['order_disabled'],r['bits'],r['probes'],
            r['refused'],r['errors'],r['collisions']) for r in result])
    print('CPU', process_time()-t)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
