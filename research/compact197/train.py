"""Fit publicly redistributable token and letter counts from CC0 corpora."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
import json
from math import isqrt
from pathlib import Path
import re

from .corpus import CC0, COMMON, common_voice, load

TOKEN = re.compile('([А-Яа-яЁё]+|[0-9]+)')
ALPHABET = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя$'


def flat(counts):
    return [v for i, count in sorted(counts.items()) for v in (i, count)]


def train(sentences, order=4, word_min=2, pair_min=3, *, soften=4, char_weights=False):
    """Count corpus events. #, $ and ^ are model states only, never emitted."""
    word = Counter()
    pairs = defaultdict(Counter)
    punct = [Counter() for _ in range(5)]  # before, between, after 1, 2 or 3+ tokens
    for _, text in sentences:
        parts = TOKEN.split(text)
        n = len(parts) // 2
        if not n:
            continue
        punct[0][parts[0]] += 1
        punct[1].update(parts[2:-1:2])
        punct[1 + min(n, 3)][parts[-1]] += 1
        prev = -2 if n == 1 else {'?': -3, '!': -4}.get(parts[-1], -1)
        for raw in parts[1::2]:
            w = '#' if raw.isdigit() else raw.lower()
            word[w] += 1
            pairs[prev][w] += 1
            prev = w

    def gaps(row):
        return {s: count for s, count in sorted(row.items())
                if len(s) <= 8 and s.isprintable() and not any(ch.isalnum() for ch in s)}

    # Reserve one entry for all new words and one for any exact digit sequence.
    vocabulary = ['', '#', *sorted(w for w in word if w != '#' and word[w] >= word_min)]
    ids = {w: i for i, w in enumerate(vocabulary)}
    # Boost less frequent forms without floating-point probabilities.
    counts = [word[w] + isqrt(soften * soften * word[w]) for w in vocabulary]
    mass = sum(counts[2:])
    counts[0] = mass // 6
    counts[1] = mass // 100

    # Store only repeated pairs, plus a weight for interpolation with unigrams.
    bigrams = {}
    for prev, row in pairs.items():
        key = prev if isinstance(prev, int) else ids.get(prev)
        if key is None:
            continue
        kept = {ids[w]: n for w, n in row.items() if w in ids and n >= pair_min}
        if kept:
            escape = row.total() - sum(kept.values()) + 2 * len(kept)
            if key < 0:
                escape += row.total() // 4
            bigrams[key] = [escape, *flat(kept)]

    # Each distinct word contributes once. This reflects the intended use
    # of letter prediction for forms absent from the model's vocabulary.
    letter = defaultdict(Counter)
    for w in word:
        if w == '#':
            continue
        weight = word[w] if char_weights else 1
        prefix = '^'
        for ch in w + '$':
            i = ALPHABET.index(ch)
            letter[''][i] += weight
            for k in range(1, min(len(prefix), order) + 1):
                letter[prefix[-k:]][i] += weight
            prefix += ch
    letter[''].update(range(len(ALPHABET)))
    characters = {ctx: flat(row) for ctx, row in sorted(letter.items())
                  if len(ctx) <= 2 or row.total() >= 2}
    return dict(format=2, words=vocabulary, counts=counts,
                next=dict(sorted(bigrams.items())), alphabet=ALPHABET, order=order,
                chars=characters, punctuation=list(map(gaps, punct)))


def dumps(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode() + b'\n'


def fit(source, extra):
    chat = list(load(source, CC0))
    model = train(chain(chat, chat, common_voice(extra)))
    model.update(source=[
        'Tatoeba rus_sentences_CC0 2026-12-26',
        'Common Voice ru/sentence-collector 0c9ff25cf2de84e278e976f48c8c74a8d89b8152',
    ], license='CC0-1.0', sha256=[CC0, COMMON])
    return model


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('corpus', type=Path)
    cli.add_argument('common', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    model = fit(args.corpus, args.common)
    blob = dumps(model)
    if len(blob) > 3_000_000:
        raise ValueError(f'Too large: {len(blob)} bytes')
    args.out.write_bytes(blob)
    print(len(model['words']) - 2, 'words', sum(len(row) // 2 for row in model['next'].values()), 'pairs',
          len(model['chars']), 'character contexts', len(blob), 'bytes', sha256(blob).hexdigest())
