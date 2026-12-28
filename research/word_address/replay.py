"""Reconstruct B4c and B4p under fresh conditional races on saved Fast logits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import entr
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.availability import categorical, fisher
from research.prose_race.context import AddressBook
from research.prose_race.context_fast import frozen_visible
from research.prose_race.context_pilot import Frozen
from research.prose_race.context_swap import Swaps
from research.prose_token.fit import TOKENIZER
from wassermark.exp_scan import detect
from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace
from . import reader

P8 = Path(__file__).parent.parent / 'prose_race'
DRAWS = 64
LEVELS = (.01, .001)
VIEWS = ('clean', 'same', 'different', 'delete', 'insert')
KINDS = ('position', 'count1', 'B4c', 'B4p')
METHODS = ('position', 'position_scan', 'count1', 'B4c', 'B4c_scan', 'B4p', 'B4p_scan')


def by_start(mass, past, starts, winner):
    """Split by address *before* the race, with the original class masses."""
    if not past:
        return mass, 0., 0.
    group = {token: p for token, p in mass.items() if (token in starts) == (winner in starts)}
    if len(group) == len(mass):
        return group, 0., 0.
    other = {token: p for token, p in mass.items() if token not in group}
    a, b = sum(group.values()), sum(other.values())
    cond = {token: p/a for token, p in group.items()}
    cost_h = float(entr([a, b]).sum())
    cost_i = cost_h - a*b*(sum(v*v for v in cond.values())+sum((v/b)**2 for v in other.values()))
    if cost_i < -1e-12:
        raise ArithmeticError('negative information cost')
    return cond, cost_h, cost_i


def races(frozen, starts, picks):
    text, ids, events = frozen.options(picks, [])
    if reader.checked_ids(text, frozen.tok, starts) != ids:
        raise ValueError('inconsistent canonical tokenization')
    tables = {name: {} for name in KINDS}
    h = info = loss_h = loss_i = 0.
    split = singleton = 0
    for i, (past, winner, mass) in enumerate(events):
        current = reader.next_address(past, starts, winner, False)
        previous = reader.next_address(past, starts, winner, True)
        cond, dh, di = by_start(mass, past, starts, winner)
        q = np.fromiter(mass.values(), float)
        ent = float(entr(q).sum())
        h += ent
        info += ent-1.+q@q
        loss_h += dh
        loss_i += di
        split += int(len(cond) < len(mass))
        singleton += int(len(cond) < 2)
        for key, address in [('position', len(past)), ('count1', LocalRace.address(past)),
                             ('B4c', current), ('B4p', previous)]:
            prob = cond if key == 'B4c' else mass
            if len(prob) >= 2:
                tables[key].setdefault(address, (i, winner, prob))
    record = dict(events=len(events), bpe=len(ids), words=len(text.split()),
                  split=split, singleton=singleton, entropy=h, information=info,
                  lost_entropy=loss_h, lost_information=loss_i,
                  **{k: len(v) for k, v in tables.items()})
    return text, tables, record


class Field:
    """One conditional field, reused across edits, and an independent null field."""
    def __init__(self, table, times, rng, bit):
        self.cache, self.table, self.times, self.rng = {}, table, times, rng
        self.bit = bit

    def __call__(self, cells):
        n = len(cells)
        result = np.empty((2, n))
        for i, pair in enumerate(cells):
            if pair not in self.cache:
                row, t = pair
                residual = float(self.rng.exponential())
                e = residual
                if row in self.table:
                    index, winner, mass = self.table[row]
                    e = self.times[index]*mass.get(t, 0.)+(0. if t == winner else residual)
                self.cache[pair] = e, residual
            result[:, i] = self.cache[pair]
        # Batch axis 0 contains the marked and null fields. Axis 1 is the bit.
        return np.stack((result, fisher(result)) if self.bit else (fisher(result), result), axis=1)


def variations(swap, text, rng):
    words = text.split()
    alternatives = [[swap.alternate(w, bool(i), mode)[0] for i, w in enumerate(words)]
                    for mode in ('same', 'different')]
    possible = [i for i in range(len(words)) if all(v[i] for v in alternatives)]
    if not possible:
        raise ValueError('No common site. Report and use separate-site fallback before continuation.')
    i = int(rng.choice(possible))
    j = int(rng.integers(len(words)+1))
    candidates = [words, *[words[:i]+[v[i]]+words[i+1:] for v in alternatives],
                  words[:i]+words[i+1:], words[:j]+['the']+words[j:]]
    encoded = [(reader.checked_ids(' '.join(t), swap.tok, swap.book.starts), len(t))
               for t in candidates]
    base, same, different = [len(v[0]) for v in encoded[:3]]
    if base != same or base == different:
        raise ArithmeticError('unexpected replacement width')
    return encoded, j


def observations(views, fields, starts, bit):
    points = []
    for ids, count in views:
        scores = [*reader.position_scores(ids, fields['position']),
                  reader.local_scores(ids, fields['count1'])]
        for kind in ('B4c', 'B4p'):
            tape = reader.tape(ids, starts, count, kind == 'B4p')
            scores.extend(reader.word_scores(tape, fields[kind]))
        row = []
        for tails in scores:
            guessed, p = reader.decision(tails[0], count)
            _, null = reader.decision(tails[1], count)
            row.append([(int(guessed == bit and p <= alpha), int(guessed != bit and p <= alpha),
                         int(null <= alpha)) for alpha in LEVELS])
        points.append(row)
    return points


def timing(text, book, key):
    tok, starts = book.tok, book.starts
    positional = ProjectedRace(tok, key)
    local = LocalRace(tok, key)
    routines = [
        lambda: positional.detect(text),
        lambda: detect(positional, text),
        lambda: local.detect(text),
        *[lambda p=p, s=s: reader.read_public(text, tok, starts, key, p, s)
          for p in (False, True) for s in (False, True)],
    ]
    elapsed = []
    for fn in routines:
        start = time.process_time_ns()
        fn()
        elapsed.append((time.process_time_ns()-start)/1e6)
    return elapsed


def trial(frozen, swap, picks, index, replicate):
    rng = np.random.default_rng([49211, index, replicate])
    bit = replicate % 2
    text, tables, record = races(frozen, swap.book.starts, picks)
    times = rng.exponential(size=record['events'])
    fields = {k: Field(tables[k], times, rng, bit) for k in KINDS}
    views, j = variations(swap, text, np.random.default_rng([49212, index, replicate]))
    data = observations(views, fields, swap.book.starts, bit)
    elapsed = timing(text, swap.book, rng.bytes(32))
    return data, record, elapsed, j


def summarize(groups):
    # Q x repetitions x edits x methods x thresholds x (correct, wrong, null)
    x = np.asarray([[a[0] for a in group] for group in groups], dtype=int)
    moments = [a[1] for group in groups for a in group]
    ms = np.asarray([a[2] for group in groups for a in group])
    insertion = np.asarray([a[3] for group in groups for a in group])
    words = np.asarray([a['words'] for a in moments])
    diagnostics = {k: float(np.mean([r[k] for r in moments])) for k in moments[0]}
    for k in ('entropy', 'information'):
        diagnostics['fraction_'+k] = diagnostics['lost_'+k]/diagnostics[k]
    results = {}
    for m, method in enumerate(METHODS):
        summary = {}
        for j, alpha in enumerate(LEVELS):
            views = {}
            clean = x[:, :, 0, m, j, 0] > 0
            for i, view in enumerate(VIEWS):
                obs = x[:, :, i, m, j]
                success = obs[:, :, 0]
                res = dict(correct=int(success.sum()), wrong=int(obs[:, :, 1].sum()),
                           abstain=int((1-obs[:, :, :2].sum(-1)).sum()),
                           by_prompt=success.sum(axis=1).tolist(),
                           kept=int(success[clean].sum()))
                if not i:
                    res['false_positive'] = int(obs[:, :, 2].sum())
                if view == 'insert':
                    res['bins'] = {}
                    for name, mask in [('initial', insertion == 0),
                                       ('middle', (insertion > 0) & (insertion < words)),
                                       ('terminal', insertion == words)]:
                        res['bins'][name] = dict(n=int(mask.sum()),
                                                correct=int(success.ravel()[mask].sum()))
                views[view] = res
            summary[str(alpha)] = views
        results[method] = dict(median_ms=float(np.median(ms[:, m])), levels=summary)
    clean_by_prompt = x[:, :, 0, :, 0, 0].mean(axis=1)
    edited_by_prompt = x[:, :, 1:, :, 0, 0].mean(axis=(1, 2))
    clean, edited = clean_by_prompt.mean(0), edited_by_prompt.mean(0)
    idx = METHODS.index('B4c_scan')
    control_idx = int(edited[:3].argmax())
    delta_clean = float(clean[idx]-clean[:3].max())
    delta = float(edited[idx]-edited[control_idx])
    rows = np.random.default_rng(49214).integers(len(groups), size=(5000, len(groups)))
    # Recompute the best of the three references on every bootstrap draw.
    boot = edited_by_prompt[rows].mean(axis=1)
    interval = np.quantile(boot[:, idx]-boot[:, :3].max(axis=1), [.025, .975]).tolist()
    comparison = dict(control=METHODS[control_idx], delta=delta, interval=interval,
                      delta_clean=delta_clean, passed=delta >= .03 and delta_clean >= -.03,
                      by_question={name: row.tolist() for name, row in zip(
                          METHODS, edited_by_prompt.T, strict=True)})
    return dict(means=diagnostics, comparison=comparison, results=results)


def run(args):
    started = time.process_time()
    reference = json.loads((P8/'context_fast.json').read_text())
    archive = json.loads((P8/'fast_raw.json').read_text())
    if digest(args.tokenizer) != TOKENIZER or digest(args.corpus) != reference['corpus_sha256']:
        raise ValueError('unrecognized tokenizer or corpus')
    tok = Tokenizer.from_file(str(args.tokenizer))
    swap = Swaps(AddressBook.load(tok, args.corpus))
    groups = []
    for row, check in zip(archive['rows'], reference['traces'], strict=True):
        index = row['index']
        path = args.trace / f'{index:02}-raw.npz'
        if digest(path) != check['sha256']:
            raise ValueError('input sequence changed')
        doc = frozen_visible(path, row)
        frozen = Frozen(doc, tok)
        draws = np.random.default_rng([49210, index]).random((DRAWS, len(doc.ids)))
        picks = categorical(frozen.p, draws)
        groups.append([trial(frozen, swap, v, index, j) for j, v in enumerate(picks)])
        print(path.name, round(time.process_time()-started, 3), flush=True)
    stats = summarize(groups)
    return dict(traces=reference['traces'], tokenizer_sha256=TOKENIZER,
                corpus_sha256=reference['corpus_sha256'], draws=DRAWS, **stats,
                cpu_seconds=time.process_time()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'tokenizer', 'corpus', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
