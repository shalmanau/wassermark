"""Enumerate the site of a single lexical replacement, conditional on its BPE width."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.availability import categorical
from research.prose_race.context import AddressBook, BOS
from research.prose_race.context_fast import DRAWS, frozen_visible
from research.prose_race.context_pilot import A, THRESHOLD, Frozen, fresh_path
from research.prose_token.fit import TOKENIZER
from wassermark.wordcode import lexical_text

NAMES = ('position', 'count1', 'adaptive')
KIND = ('different', 'same')
OPTIONS = {
    'en': ('denser', 'other', 'different', 'condensation', 'inhomogeneous', 'diminishes'),
    'ru': ('ядро', 'сила', 'свет', 'лед', 'направление', 'меньше', 'молекула', 'и', 'в'),
}


def language(word):
    return 'en' if word.isascii() else 'ru'


class Swaps:
    def __init__(self, book):
        self.book = book
        self.tok = book.tok
        self.pool = {}
        for lang in OPTIONS:
            self.pool[lang] = OPTIONS[lang]+tuple(sorted(w for w in book.nonrare
                                                     if language(w) == lang))

    @lru_cache(maxsize=16384)
    def part(self, word, lead):
        return self.tok.encode((' ' if lead else '')+word, add_special_tokens=False).ids

    @lru_cache(maxsize=8192)
    def alternate(self, word, lead, kind):
        old = self.part(word, lead)
        for option in self.pool[language(word)]:
            if word == option:
                continue
            new = self.part(option, lead)
            if (len(new) == len(old)) == (kind == 'same'):
                return option, new
        return None, None

    def edits(self, text):
        words = text.split()
        parts = [self.part(word, bool(i)) for i, word in enumerate(words)]
        ids = sum(parts, [])
        if ids != self.tok.encode(text, add_special_tokens=False).ids:
            raise ValueError('Unexpected cross-word merge')
        found = {'original': [self.cells(ids, verify=True)]}
        for kind in KIND:
            variants, offset = [], 0
            for i, (word, piece) in enumerate(zip(words, parts, strict=True)):
                option, change = self.alternate(word, bool(i), kind)
                if change is not None:
                    new = ids[:offset]+change+ids[offset+len(piece):]
                    changed = words[:i]+[option]+words[i+1:]
                    check = self.tok.encode(' '.join(changed), add_special_tokens=False).ids
                    if new != check or word == option or ((len(new) == len(ids)) != (kind == 'same')):
                        raise ValueError('Edit mismatch')
                    variants.append(self.cells(new))
                offset += len(piece)
            found[kind] = variants
        return found

    def cells(self, ids, verify=False):
        """One pass over the three address schemes, sharing occurrence counts."""
        rows = {name: [] for name in NAMES}
        occurrences = defaultdict(int)
        parent, previous = BOS, BOS
        for i, token in enumerate(ids):
            row = (previous, occurrences[previous])
            occurrences[previous] += 1
            if previous in self.book.common:
                pair = (parent, previous)
                adaptive = (pair, occurrences[pair])
                occurrences[pair] += 1
            else:
                adaptive = ((previous,), row[1])
            rows['position'].append((i, token))
            rows['count1'].append((row, token))
            rows['adaptive'].append((adaptive, token))
            parent, previous = previous, token
        if verify:
            other = self.book.cells(ids)
            if any(list(other[m].items()) != rows[m] for m in NAMES):
                raise ValueError('Accelerated address generation discrepancy')
        return rows


def overlap(swap, path, fast):
    rows = json.loads(path.read_text())
    observed = [('ar4', str(row['code']), row['text'], row['sha256']) for row in rows]
    for i in range(1, 12, 2):
        text = json.loads((fast/f'{i:02}-marked.json').read_text())['text']
        observed.append(('fast', str(i), text, hashlib.sha256(text.encode()).hexdigest()))
    if len(observed) != 14:
        raise ValueError('Expected eight AR and six Fast responses')
    records = []
    for family, code, text, sha in observed:
        if sha != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError('Response changed')
        normal = lexical_text(text)
        fields = swap.edits(normal)
        result = dict(family=family, code=code, lang=language(normal.split()[0]), sha256=sha,
                      n_words=len(normal.split()), n_tokens=len(fields['original'][0]['position']))
        for kind in KIND:
            variants = fields[kind]
            metrics = {'available': len(variants)}
            for name in NAMES:
                original = set(fields['original'][0][name])
                retained, corr = [], []
                for item in variants:
                    cardinal = len(original.intersection(item[name]))
                    retained.append(cardinal/len(original))
                    corr.append(cardinal/math.sqrt(len(original)*len(item[name])))
                metrics[name] = dict(retained=float(np.mean(retained)), minimum=min(retained),
                                     correlation=float(np.mean(corr)))
            result[kind] = metrics
        records.append(result)
    return records


class ConditionalField:
    """One realized conditional field over all editions of this answer."""
    def __init__(self, winners, arrivals, rng):
        self.winners, self.arrivals, self.rng = winners, arrivals, rng
        self.cache = {}

    def evidence(self, cells, words):
        true, other, retained = 0., 0., 0
        for pair in cells:
            if pair not in self.cache:
                tag, symbol = pair
                e = float(self.rng.exponential())
                hit = False
                if tag in self.winners:
                    r, winner, mass = self.winners[tag]
                    hit = winner == symbol
                    e = mass.get(symbol, 0.)*self.arrivals[r]+(0. if hit else e)
                self.cache[pair] = -math.log(-math.expm1(-e)), e, hit
            a, b, same = self.cache[pair]
            true += a
            other += b
            retained += same
        p = min(1., 2.*float(gammaincc(len(cells), true))) if words >= 8 and true > other else 1.
        ok = p <= THRESHOLD
        return (int(p <= .01), int(ok), (1-A)*(1-p) if ok else 0., retained)


def trial(swap, frozen, selected, row):
    field = np.random.default_rng(74830+row)
    text, races, n = fresh_path(swap.book, [frozen], [selected])
    arrivals = field.exponential(size=n)
    edits = swap.edits(text)
    count = len(text.split())
    outcome = {}
    for mode in NAMES:
        current = ConditionalField(races[mode], arrivals, field)
        points = []
        for kind in ('original',)+KIND:
            values = np.asarray([current.evidence(x[mode], count) for x in edits[kind]])
            if not len(values):
                raise ValueError('No available sites')
            points.append([*values.mean(0), float(values[:, 1].min()), len(values), count])
        outcome[mode] = points
    return outcome


def summarize(rows):
    results = {}
    for name in NAMES:
        data = np.asarray([[t[name] for t in group] for group in rows])
        measured = data[:, :, 0, 1] > 0
        views = {}
        for j, kind in enumerate(('original',)+KIND):
            points = data[:, :, j]
            stats = dict(zip(('standalone', 'correct', 'app', 'retained', 'worst_correct',
                              'available', 'words'), points.mean((0, 1)).tolist(), strict=True))
            stats['app_by_prompt'] = points[:, :, 2].mean(1).tolist()
            stats['all_conditional'] = float(points[measured, 4].mean()) if measured.any() else None
            stats['retained_fraction'] = float((points[:, :, 3]/data[:, :, 0, 3]).mean())
            stats['actual_sites'] = int(points[:, :, 5].sum())
            stats['possible_sites'] = int(points[:, :, 6].sum())
            views[kind] = stats
        results[name] = views
    delta = {v: results['count1'][v]['app']-results['position'][v]['app']
             for v in ('original',)+KIND}
    by_group = [np.array(results[n]['different']['app_by_prompt']) for n in NAMES]
    gain = int((by_group[1] > by_group[0]).sum())
    passed = delta['different'] >= .15 and min(delta['original'], delta['same']) >= -.05
    return dict(passed=passed, improved_questions=gain, delta=delta, methods=results)


def run(args):
    start = time.process_time()
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError('Wrong tokenizer')
    tok = Tokenizer.from_file(str(args.tokenizer))
    swap = Swaps(AddressBook.load(tok, args.corpus))
    actual = overlap(swap, args.edits, args.fast)
    saved = json.loads(Path(__file__).with_name('context_fast.json').read_text())
    archive = json.loads(Path(__file__).with_name('fast_raw.json').read_text())
    rng = np.random.default_rng(74821)
    groups = []
    for i, (row, old) in enumerate(zip(archive['rows'], saved['traces'], strict=True)):
        path = args.trace/f"{row['index']:02}-raw.npz"
        if digest(path) != old['sha256'] or digest(args.corpus) != saved['corpus_sha256']:
            raise ValueError('Changed input')
        doc = frozen_visible(path, row)
        frozen = Frozen(doc, tok)
        picks = categorical(frozen.p, rng.random((DRAWS, len(doc.ids))))
        rng.integers(2**62, size=DRAWS)
        count = 4 if args.pilot else DRAWS
        groups.append([trial(swap, frozen, picks[j], i*DRAWS+j) for j in range(count)])
        print(path.name, round(time.process_time()-start, 3), flush=True)
    return dict(pilot=args.pilot, responses=actual, draws=count, **summarize(groups),
                cpu_seconds=time.process_time()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'fast', 'tokenizer', 'corpus', 'out', 'edits'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
