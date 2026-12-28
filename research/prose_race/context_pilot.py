"""P8d. Fresh context counters against insertion, deletion and ordinary retyping."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer
import torch

from research.diffusion.align import digest
from research.prose_race.availability import FAMILIES, categorical, documents, fisher, verify
from research.prose_race.context import AddressBook, METHODS
from research.prose_race.lexical import ALPHA, normalize
from research.prose_token.fit import TOKENIZER
from wassermark.evaluation import paired_delta
from wassermark.prose_token import VOCAB
from wassermark.wordcode import lexical_text

ALL = METHODS + ('kh0', 'kh1')
EDITS = ('original', 'delete', 'insert', 'common_10pct', 'replace')
A = 24/4093
THRESHOLD = (.01-A)/2
DRAWS = 64
STATS = ('read', 'read_strict', 'direction', 'null', 'wrong', 'units', 'words', 'retained',
         'binary', 'presence', 'legacy_binary', 'legacy_presence', 'length_changed')


def variations(text, seed):
    rng = np.random.default_rng(seed)
    tokens = text.split()
    n = len(tokens)
    d = int(rng.integers(n)) if n else 0
    j = int(rng.integers(n+1))
    added = list(tokens)
    choices = ('the', 'and', 'of', 'to', 'in')
    for pos in sorted(rng.choice(n+1, size=max(1, (n+9)//10), replace=False), reverse=True):
        added.insert(pos, choices[int(rng.integers(len(choices)))])
    changed = list(tokens)
    if n:
        changed[d] = 'different' if tokens[d] != 'different' else 'unusually'
    return (text, ' '.join(tokens[:d]+tokens[d+1:]),
            ' '.join(tokens[:j]+['the']+tokens[j:]), ' '.join(added), ' '.join(changed))


def read(exponential, bit, n_words):
    """The input is -log U for bit one and -log(1-U) for bit zero."""
    n = len(exponential)
    if n_words < 8 or n == 0:
        return False, 1.
    true_score, other = float(fisher(exponential).sum()), float(exponential.sum())
    correct = true_score > other if bit else true_score >= other
    return correct, min(1., 2.*float(gammaincc(n, max(true_score, other))))


def result(exp, null, bit, words, retained, length_changed):
    correct, p = read(exp, bit, words)
    one = float(gammaincc(len(exp), fisher(exp).sum())) if len(exp) and words >= 8 else 1.
    def app(probability, binary, legacy):
        if (binary and not correct) or probability > THRESHOLD/(1+legacy):
            return 0.
        return (1-A)*(1-probability)**(1+2*legacy)
    return (correct and p <= .01, correct and p <= .001, correct, null,
            not correct and p <= .01, len(exp), words, retained,
            app(p, True, 0), app(one, False, 0), app(p, True, 1), app(one, False, 1), length_changed)


class Frozen:
    """One trajectory and its context-dependent, merged candidate classes."""
    def __init__(self, doc, tok):
        self.doc, self.tok = doc, tok
        self.p = doc.distribution(.9, 64)
        self.pieces = [[tok.decode([int(i)]) if p else '' for i, p in zip(ids, row, strict=True)]
                       for ids, row in zip(doc.ids, self.p, strict=True)]
        self.cache = {}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def classes(self, ix, prefix, previous_docs):
        words = lexical_text(prefix).split()
        last = words[-1] if words else ''
        multi = len(words) > 1 or previous_docs
        joined = bool(prefix and ALPHA.match(prefix[-1].lower()))
        key = ix, last, multi, joined
        if key in self.cache:
            return self.cache[key]
        context = last if joined else last+' '
        lead = ' ' if multi else ''
        old = self.encode(lead+last) if last else []
        def code(piece):
            if not piece or '\ufffd' in piece:
                return None
            new = lexical_text(context+piece)
            seq = self.encode(lead+new) if new else []
            if len(seq) > len(old) and seq[:len(old)] == old:
                return int(seq[len(old)])
            return None
        classes = [code(piece) for piece in self.pieces[ix]]
        mass = normalize(classes, self.p[ix])
        self.cache[key] = (classes, mass)
        return classes, mass

    def options(self, picks, prior):
        ids = self.doc.ids[np.arange(len(self.p)), picks].tolist()
        full = lexical_text(self.tok.decode(ids))
        lead = ' ' if prior else ''
        encoded = self.encode(lead+full) if full else []
        events = []
        for j in np.flatnonzero(self.doc.allowed):
            prefix = self.tok.decode(ids[:j])
            piece = self.pieces[j][picks[j]]
            if '\ufffd' in prefix or '\ufffd' in piece:
                continue
            before, after = lexical_text(prefix), lexical_text(prefix+piece)
            a = self.encode(lead+before) if before else []
            b = self.encode(lead+after) if after else []
            if len(b) <= len(a) or b[:len(a)] != a:
                continue
            classes, mass = self.classes(int(j), prefix, bool(prior))
            winner = classes[picks[j]]
            if winner != b[len(a)]:
                raise ValueError("Unstable local extension")
            if len(mass) >= 2:
                events.append((prior+a, winner, mass))
        return full, encoded, events


def fresh_path(book, docs, sample):
    texts, ids, events = [], [], []
    for doc, selected in zip(docs, sample, strict=True):
        text, encoded, local = doc.options(selected, ids)
        if text:
            texts.append(text)
        events.extend(local)
        ids.extend(encoded)
    original = ' '.join(texts)
    if ids != docs[0].encode(original):
        raise ValueError("Cross-document segmentation changed")
    tags = book.tags(ids)
    races = {name: {} for name in METHODS}
    for r, (past, winner, mass) in enumerate(events):
        selected = tags[len(past)] if past == ids[:len(past)] else book.tags(past)[-1]
        for name, tag in zip(METHODS, selected, strict=True):
            if tag is not None:
                races[name].setdefault(tag, (r, winner, mass))
    return original, races, len(events)


def fresh_trial(book, docs, sample, seed, bit, rng):
    text, races, m = fresh_path(book, docs, sample)
    views = variations(text, seed)
    cells = [book.cells(docs[0].encode(v)) for v in views]
    race_time = rng.exponential(size=m)
    out = {}
    for method in METHODS:
        field, used = {}, races[method]
        points = []
        for index, view in enumerate(views):
            exp, independent, retained = [], [], 0
            for tag, symbol in cells[index][method].items():
                pair = tag, symbol
                if pair not in field:
                    z = float(rng.exponential())
                    cond = z
                    if tag in used:
                        r, winner, mass = used[tag]
                        cond = mass.get(symbol, 0.)*race_time[r]+(0. if winner == symbol else z)
                    field[pair] = cond, z
                e, z = field[pair]
                exp.append(e)
                independent.append(z)
                retained += int(tag in used and symbol == used[tag][1])
            n = len(view.split())
            false_positive = read(np.asarray(independent), bit, n)[1] <= .01
            points.append(result(np.asarray(exp), false_positive, bit, n, retained,
                                 len(cells[index]['position']) != len(cells[0]['position'])))
        out[method] = points
    return out, views


class MarkLLMField:
    """The EXPUtils.seed_rng index for kh=0 or kh=1, with exact CPU torch draws."""
    def __init__(self, key, bit):
        self.key = int(key)
        self.bit = bit
        self.rng = torch.Generator(device='cpu')
        self.rows = {}

    def base(self, context):
        if context not in self.rows:
            self.rng.manual_seed(self.key*int(context))
            self.rows[context] = torch.rand(VOCAB, generator=self.rng).numpy()
        return self.rows[context]

    def scores(self, context, ids):
        u = np.asarray(self.base(context)[ids], dtype=np.float64)
        # Exact zeros can occur in a finite 24-bit table.
        u = np.maximum(u, 2.**-25)
        return -np.log(u) if self.bit else -np.log1p(-u)

    def sample(self, docs, picks, kh):
        chunks, previous = [], None
        for doc, fallback in zip(docs, picks, strict=True):
            output = []
            for j, p in enumerate(doc.p):
                context = previous if kh else 1
                unavailable = kh and j > 0 and doc.doc.steps[j-1] > doc.doc.steps[j]
                ids = doc.doc.ids[j]
                if context is None or unavailable:
                    code = int(ids[fallback[j]])
                else:
                    active = p > 0
                    races = self.scores(context, ids[active])/p[active]
                    code = int(ids[active][np.argmin(races)])
                output.append(code)
                previous = code
            chunks.append(doc.tok.decode(output))
        return lexical_text(' '.join(chunks))

    def evidence(self, ids, kh):
        pairs = set(zip(ids[:-1], ids[1:])) if kh else {(1, v) for v in ids}
        return np.array([self.scores(ctx, token) for ctx, token in sorted(pairs)])


def controls(docs, sample, seed, bit, key, null_views):
    field = MarkLLMField(key, bit)
    out = {}
    for kh in (0, 1):
        content = field.sample(docs, sample, kh)
        measured = []
        size = len(docs[0].encode(content))
        for text, clean in zip(variations(content, seed), null_views, strict=True):
            exp = field.evidence(docs[0].encode(text), kh)
            key0 = field.evidence(docs[0].encode(clean), kh)
            false_positive = read(key0, bit, len(clean.split()))[1] <= .01
            measured.append(result(exp, false_positive, bit, len(text.split()), 0,
                                   len(docs[0].encode(text)) != size))
        out['kh'+str(kh)] = measured
    return out


def evaluate_group(book, docs, seeds, verbose=False):
    rng, field, keygen = (np.random.default_rng(int(seed)) for seed in seeds)
    choices = [categorical(x.p, rng.random((DRAWS, len(x.p)))) for x in docs]
    values = np.zeros((len(ALL), len(EDITS), DRAWS, len(STATS)), dtype=float)
    for k in range(DRAWS):
        seed = int(rng.integers(2**62))
        key = int(keygen.integers(1, 2**31))
        sample = [x[k] for x in choices]
        trial, normal = fresh_trial(book, docs, sample, seed, k % 2, field)
        trial.update(controls(docs, sample, seed, k % 2, key, normal))
        values[:, :, k] = np.asarray([trial[x] for x in ALL])
        if verbose and k and not k % 16:
            print('draws', k, flush=True)
    return values


def summarize(values, lengths):
    report = dict(n_groups=len(values), raw_lengths=lengths, methods={})
    for i, name in enumerate(ALL):
        records = {}
        for j, view in enumerate(EDITS):
            data = values[:, i, j]
            stats = dict(zip(STATS, data.mean((0, 1)).tolist(), strict=True))
            stats['by_group'] = {key: data[:, :, STATS.index(key)].mean(1).tolist()
                                 for key in ('read', 'direction')}
            records[view] = stats
        report['methods'][name] = records
    return report


def decide(reports, sources):
    def lookup(family, method, view):
        return np.array(reports[family]['single']['methods'][method][view]['by_group']['read'])
    diff = {}
    for view in EDITS:
        diff[view] = {}
        for name in ALL:
            if name == 'count1':
                continue
            output = [np.mean([lookup(f, m, view) for f in FAMILIES], axis=0)
                      for m in ('count1', name)]
            diff[view][name] = paired_delta(*output, sources, draws=5000, seed=74814)
    for f in FAMILIES:
        delta = lambda v: float(np.mean(lookup(f, 'count1', v)-lookup(f, 'position', v)))
        reports[f]['passed'] = bool(delta('delete') >= .02 and delta('original') >= -.02)
        reports[f]['adaptive_gain'] = float(np.mean(lookup(f, 'adaptive', 'common_10pct')
                                                    -lookup(f, 'count1', 'common_10pct')))
    return dict(paired=diff, passed=bool(all(r['passed'] for r in reports.values())
                                      and diff['delete']['position']['lo'] > 0))


def run(args):
    verify(args.trace)
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Tokenizer not pinned")
    args.cache.mkdir(exist_ok=True, parents=True)
    start = time.process_time()
    tok = Tokenizer.from_file(str(args.tokenizer))
    book = AddressBook.load(tok, args.corpus)
    base = [np.random.default_rng(i) for i in (74811, 74812, 74813)]
    result, sources = {}, None
    for family in FAMILIES:
        docs = [Frozen(d, tok) for d in documents(args.trace, family)]
        names = [x.doc.source for x in docs]
        if sources is not None and sources != names:
            raise ValueError("Pairing mismatch")
        sources = names
        result[family] = {}
        for width, label in ((1, 'single'), (8, 'combined')):
            lengths, rows = [], []
            for i in range(0, len(docs), width):
                seed = [int(g.integers(2**62)) for g in base]
                current = docs[i:i+width]
                lengths.append(sum(len(x.p) for x in current))
                path = args.cache/f'{family}-{width}-{i:02}.npz'
                if path.exists():
                    with np.load(path, allow_pickle=False) as archive:
                        if archive['seed'].tolist() != seed or str(archive['code']) != digest(__file__):
                            raise ValueError("Use checkpoints of the same script and inputs")
                        row = archive['row']
                else:
                    row = evaluate_group(book, current, seed)
                    np.savez_compressed(path, row=row, seed=seed, code=digest(__file__))
                rows.append(row)
                print(family, label, i, lengths[-1], round(time.process_time()-start, 3), flush=True)
            result[family][label] = summarize(np.stack(rows), lengths)
    return dict(draws=DRAWS, tokenizer_sha256=TOKENIZER, corpus_sha256=digest(args.corpus),
                torch=torch.__version__, families=result, **decide(result, sources),
                cpu_seconds_this_run=time.process_time()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'tokenizer', 'corpus', 'out', 'cache'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
