"""C3. Match prompts by identity before accessing the two rewritten answers."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from research.content.geometry import split_text
from research.prose_context.prepare import digest

COMMIT = 'c166dc516eaa329f8da70cfd4606ed8605623e69'
HASHES = {
    'gpt-4o-mini': '26e3713b8ab977587ed2c46a1fe1e893d6a0447f4bd0d2ee7105111bc448815d',
    'gpt3': '88f99a300ecfdf5b147eb731f854925c4f7d88adc1719e5bf1465e7ed5a96a09',
}
WINDOW = (32, 640)
PILOT = (37, 53, 58, 61, 77, 80, 103, 107, 110, 115, 123, 129, 132, 143, 163, 167)
LIST = re.compile(r'(?:^|\n)\s*(?:[-*#•]|\d+[.)])\s|[*#]|(?:^|\s)\d+\.\s+[A-Z]')


def plain(value):
    return value if isinstance(value, str) else value[0]


def tidy(s):
    return ' '.join(s.split())


def signature(s):
    return hashlib.sha256(tidy(s).lower().encode()).hexdigest()


def eligible(x):
    y = split_text(x)
    return (125 <= len(x.split()) <= 350 and 8 <= len(y) <= 14
            and min(len(s.split()) for s in y) >= 3 and x.strip()[-1] in '.?!'
            and not LIST.search(x))


def pathname(root, name):
    return root/'data'/(name+'.jsonl_pp_pp2')


def population(root):
    sources = {}
    lo, hi = WINDOW
    for name in HASHES:
        path = pathname(root, name)
        if digest(path) != HASHES[name]:
            raise ValueError(f'expected SEFD commit {COMMIT} for {name}')
        rows = {}
        with path.open() as handle:
            for i, line in enumerate(handle):
                obj = json.loads(line)
                prompt = signature(obj['prefix'])
                if prompt in rows or i < lo or i >= hi:
                    rows[prompt] = None
                else:
                    rows[prompt] = (i, plain(obj['gen_completion']))
        sources[name] = rows
    a, b = sources.values()
    pairs = [(r, b[p]) for p, r in a.items() if r and b.get(p)]
    if not all(r[0] == s[0] for r, s in pairs):
        raise ValueError('rows do not line up across models')
    plain_pairs = [(i, u, v) for (i, u), (_, v) in pairs if eligible(u) and eligible(v)]
    equal = [(i, len(split_text(u))) for i, u, v in plain_pairs if len(split_text(u)) == len(split_text(v))]
    chosen = equal[:len(PILOT)]
    if tuple(x[0] for x in chosen) != PILOT:
        raise ValueError('pilot membership changed')
    return dict(pairs=len(pairs), plain=len(plain_pairs), equal=len(equal),
                ids=list(PILOT), lengths=[x[1] for x in chosen])


@dataclass(frozen=True)
class Answer:
    clean: tuple[str, ...]
    dipper: tuple[str, ...]
    twice: tuple[str, ...]
    links: tuple[bool, bool]


def last_input_agrees(text, meta):
    """Check that the last logged input window is a suffix of its stated source."""
    last = tidy(meta.get('final_input', '')).rpartition('<sent>')[2].partition('</sent>')[0]
    return bool(last.strip()) and tidy(text).endswith(last.strip())


def entry(row):
    x = plain(row['gen_completion'])
    a = row['paraphrase_outputs']['lex_40_order_40']
    b = row['paraphrase_outputs_2']['lex_40_order_40']
    y, z = (plain(t['output']) for t in (a, b))
    return Answer(split_text(x), split_text(y), split_text(z),
                  (last_input_agrees(x, a), last_input_agrees(y, b)))


def answers(root):
    chosen = {}
    for model in HASHES:
        rows = {}
        with pathname(root, model).open() as handle:
            for i, line in enumerate(handle):
                if i in PILOT:
                    row = json.loads(line)
                    rows[i] = (signature(row['prefix']), entry(row))
                if i == PILOT[-1]:
                    break
        chosen[model] = rows
    a, b = chosen.values()
    for i in PILOT:
        if a[i][0] != b[i][0]:
            raise ValueError('unpaired prompt')
        yield i, (a[i][1], b[i][1])


def diagnostic(source, mode):
    """Perturb a single segmentation decision, keep every word and punctuation mark."""
    i = (len(source)-1)//2
    if mode == 'merge':
        out = source[:i]+(' '.join(source[i:i+2]),)+source[i+2:]
    elif mode == 'split':
        words = source[i].split()
        h = len(words)//2
        if not h:
            raise ValueError('too short to split')
        out = source[:i]+(' '.join(words[:h]), ' '.join(words[h:]))+source[i+1:]
    else:
        raise KeyError(mode)
    if ' '.join(source) != ' '.join(out):
        raise ValueError('text changed in a segmentation test')
    return out


def allocate(parts, m):
    """Order-preserving nearest position. Empty items and multiple sentences are legal."""
    bins = [[] for _ in range(m)]
    for j, text in enumerate(parts):
        bins[((2*j+1)*m)//(2*len(parts))].append(text)
    return tuple(tuple(r) for r in bins)


def spans(pair, mode):
    m = len(pair[0].clean)
    if m != len(pair[1].clean):
        raise ValueError('source sentence counts differ')
    a, b = [allocate(getattr(x, mode), m) for x in pair]
    return tuple(zip(a, b, strict=True))


def blend(mapping, path):
    return split_text(' '.join(text for row, option in zip(mapping, path, strict=True)
                               for text in row[option]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(population(p.parse_args().root)))
