"""P8b. Matched lexical EXP and type-reuse controls on fixed saved states."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.availability import (
    FAMILIES, ROOT, categorical, documents, pvalue, verify,
)
from research.prose_token.fit import TOKENIZER
from wassermark.wordcode import lexical_text

TRAJECTORIES, REPLICATES, TYPE_DRAWS = 128, 16, 512
CASES = ((.9, 64, False), (.65, 16, False))
LEVELS = (.01, .001)
ALPHA = re.compile('[a-zа-яё]')


def longest(old, new):
    return new[-1] if len(new) == len(old)+1 and new[:-1] == old else None


def normalize(groups, probs):
    weights = Counter()
    for c, p in zip(groups, probs, strict=True):
        if c is not None and p:
            weights[c] += float(p)
    mass = sum(weights.values())
    return {c: v/mass for c, v in weights.items()}


def initial(words):
    return tuple(word[0] for word in words)


class Classes:
    def __init__(self, tok, doc, probs):
        self.tok = tok
        self.cache = {}
        self.probs = probs
        self.pieces = [[tok.decode([int(i)]) if p else '' for i, p in zip(ids, row, strict=True)]
                       for ids, row in zip(doc.ids, probs, strict=True)]

    def encode(self, text):
        return tuple(self.tok.encode(text, add_special_tokens=False).ids)

    def options(self, ix, prefix, words):
        # The Qwen pretokenizer splits at spaces between normalised words.
        # All earlier words are unchanged. Cache using only the final word.
        last = words[-1] if words else ''
        multi = len(words) > 1
        joined = bool(prefix and ALPHA.match(prefix[-1].lower()))
        key = ix, last, multi, joined
        if key in self.cache:
            return self.cache[key]
        context = last if joined else last+' '
        lead = ' ' if multi else ''
        old_ids = self.encode(lead+last)
        old_letters = initial([last] if last else [])
        tokens, initials = [], []
        for piece in self.pieces[ix]:
            if not piece or '\ufffd' in piece:
                tokens.append(None)
                initials.append(None)
                continue
            new = lexical_text(context+piece)
            new_words = new.split()
            tokens.append(longest(old_ids, self.encode(lead+new)))
            initials.append(longest(old_letters, initial(new_words)))
        result = {name: (groups, normalize(groups, self.probs[ix]))
                  for name, groups in [('bpe', tokens), ('initial', initials)]}
        self.cache[key] = result
        return result

    def trace(self, ids, chosen, modes):
        races = {name: {} for name, _, _ in modes}
        high = {name: -1 for name in races}
        raw = ''
        terms = ()
        seq = ()
        for ix, pick in enumerate(chosen):
            prefix, before, previous = raw, terms, seq
            raw = self.tok.decode(ids[:ix+1])
            text = lexical_text(raw)
            terms, seq = tuple(text.split()), self.encode(text)
            if '\ufffd' in prefix or '\ufffd' in raw:
                continue
            available = self.options(ix, prefix, before)
            positions = {'bpe': len(previous), 'initial': len(before)}
            observed = {'bpe': longest(previous, seq), 'initial': longest(initial(before), initial(terms))}
            for kind, expected in observed.items():
                if expected != available[kind][0][pick]:
                    raise ValueError(f"Local canonicalisation mismatch at {ix} for {kind}")
            for name, kind, mask in modes:
                pos = positions[kind]
                if not mask[ix] or observed[kind] is None or high[name] >= pos:
                    continue
                groups, mass = available[kind]
                winner = groups[pick]
                if not mass.get(winner, 0.) > 0:
                    raise ValueError("Winning class has zero mass")
                races[name][pos] = (winner, mass)
                high[name] = pos
        return races, terms, seq, '\ufffd' in raw


def paired_keys(races, original, edited, rng):
    """Draw correct conditional U for winners and for alternative exposed losers."""
    width = max(len(original), len(edited))
    t = rng.exponential(size=(REPLICATES, width))
    fresh = rng.exponential(size=t.shape)
    fresh_edit = rng.exponential(size=t.shape)
    same = [i for i, (a, b) in enumerate(zip(original, edited)) if a == b]
    fresh_edit[:, same] = fresh[:, same]
    def read(seq, independent):
        winner = np.zeros(len(seq), dtype=bool)
        mass = np.zeros(len(seq))
        competitive = 0
        for j, symbol in enumerate(seq):
            if j in races:
                chosen, freq = races[j]
                winner[j] = symbol == chosen
                mass[j] = freq.get(symbol, 0.)
                competitive += int(winner[j] and len(freq) >= 2)
        exp = independent[:, :len(seq)]*(~winner) + mass*t[:, :len(seq)]
        return pvalue(exp), int(winner.sum()), competitive
    return read(original, fresh), read(edited, fresh_edit), pvalue(fresh[:, :len(original)])


def count_trials(counter, tag, pv):
    for alpha in LEVELS:
        counter[tag+'_'+str(alpha)] += int(np.sum(pv <= alpha))


def accum_stats(c, races, original, edited, broken, rng):
    clean, cut, null = paired_keys(races, original, edited, rng)
    c.update(draws=REPLICATES, trajectories=1, broken=int(broken),
             n_read=len(original), n_read_after=len(edited), races=len(races),
             competitive=sum(len(mass) >= 2 for _, mass in races.values()),
             retained=clean[1], retained_after=cut[1],
             competitive_retained=clean[2], competitive_after=cut[2],
             mean_p_sum=sum(mass[chosen] for chosen, mass in races.values()))
    count_trials(c, 'clean', clean[0])
    count_trials(c, 'deleted', cut[0])
    count_trials(c, 'null', null)


def fresh_trial(tok, d, p, family, rng):
    modes = [('bpe', 'bpe', d.allowed), ('initial', 'initial', d.allowed)]
    if family == 'fast':
        modes.extend([(x+'_full_prefix', x, np.ones_like(d.allowed)) for x in ('bpe', 'initial')])
    tables = Classes(tok, d, p)
    counters = {name: Counter() for name, _, _ in modes}
    choices = categorical(p, rng.random((TRAJECTORIES, len(p))))
    for row in choices:
        ids = d.ids[np.arange(len(p)), row].tolist()
        races, terms, seq, broken = tables.trace(ids, row, modes)
        which = int(rng.integers(len(terms))) if terms else 0
        edited = terms[:which]+terms[which+1:]
        surfaces = {'bpe': (seq, tables.encode(' '.join(edited))),
                    'initial': (initial(terms), initial(edited))}
        for name, kind, _ in modes:
            accum_stats(counters[name], races[name], *surfaces[kind], broken, rng)
    return counters


def reuse_trial(tok, d, p, rng):
    """Draw the *same* raw-token type field for all choices within each document."""
    raw, remap = np.unique(d.ids[p > 0], return_inverse=True)
    raw_count = len(raw)
    indices = np.zeros_like(d.ids)
    indices[p > 0] = remap
    field = rng.exponential(size=(TYPE_DRAWS, raw_count))
    rates = np.divide(1., p, out=np.full_like(p, np.inf), where=p > 0)
    pick = np.argmin(field[:, indices]*rates, axis=2)
    raw_ids = d.ids[np.arange(len(p)), pick]
    texts = tok.decode_batch(raw_ids.tolist())
    trials = []
    unknown = set()
    for ids, text in zip(raw_ids, texts, strict=True):
        plain = lexical_text(text)
        words = plain.split()
        i = int(rng.integers(len(words))) if words else 0
        changed = ' '.join(words[:i]+words[i+1:])
        before, after = [set(tok.encode(x, add_special_tokens=False).ids) for x in (plain, changed)]
        trials.append((set(ids.tolist()), before, after))
        unknown.update(before | after)
    extra = sorted(unknown-set(raw.tolist()))
    if extra:
        field = np.column_stack((field, rng.exponential(size=(TYPE_DRAWS, len(extra)))))
    index = {x: j for j, x in enumerate(raw.tolist()+extra)}
    out = Counter(draws=TYPE_DRAWS, broken=sum('\ufffd' in text for text in texts),
                  trajectories=TYPE_DRAWS)
    for row, units in zip(field, trials, strict=True):
        for label, types in zip(('hidden', 'clean', 'deleted'), units, strict=True):
            exp = row[[index[t] for t in types]]
            count_trials(out, label, pvalue(exp))
            out[label+'_types'] += len(types)
    return out


def describe(rows):
    c = sum(rows, Counter())
    result = dict(draws=c['draws'], trajectories=c['trajectories'], broken=c['broken'])
    if c['races']:
        result.update(races=c['races'], read=c['n_read'], competitive=c['competitive'],
                      retained_fraction=c['retained']/c['races'],
                      retained_after=c['retained_after']/c['races'],
                      competitive_retained=c['competitive_retained'],
                      competitive_after=c['competitive_after'],
                      mean_winning_mass=c['mean_p_sum']/c['races'])
    else:
        result.update(mean_hidden_types=c['hidden_types']/c['draws'],
                      mean_canonical_types=c['clean_types']/c['draws'])
    for alpha in LEVELS:
        fields = {}
        for tag in ('clean', 'deleted', 'null' if c['races'] else 'hidden'):
            name = tag+'_'+str(alpha)
            fields[tag] = c[name]/c['draws']
            fields[tag+'_by_question'] = [r[name]/r['draws'] for r in rows]
        result[str(alpha)] = fields
    return result


def run(args):
    verify(args.trace)
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Wrong BPE vocabulary")
    tok = Tokenizer.from_file(str(args.tokenizer))
    prior = json.loads((ROOT/'research/prose_race/availability.json').read_text())
    out = dict(seed=74120, trajectories=TRAJECTORIES, conditional_draws=REPLICATES,
               type_draws=TYPE_DRAWS, tokenizer_sha256=TOKENIZER, families={})
    rng = np.random.default_rng(74120)
    start = time.process_time()
    for family in FAMILIES:
        results = []
        docs = documents(args.trace, family)
        for config in CASES:
            records = {}
            for i, d in enumerate(docs):
                p = d.distribution(*config)
                sample = fresh_trial(tok, d, p, family, rng)
                sample['type'] = reuse_trial(tok, d, p, rng)
                for name, value in sample.items():
                    records.setdefault(name, []).append(value)
                if (i+1) % 8 == 0:
                    print(family, config, i+1, round(time.process_time()-start, 2), flush=True)
            result = dict(temperature=config[0], k=config[1], methods={})
            for name, values in records.items():
                row = describe(values)
                result['methods'][name] = row
                print(family, config, name, *[round(row['0.01'][k], 5)
                      for k in ('clean', 'deleted')], flush=True)
            ref = next(x for x in prior['families'][family]['cases'] if
                       (x['temperature'], x['k'], x['top_p_min_p']) == config)
            if config == CASES[0]:
                tpr = result['methods']['bpe']['0.01']['clean']
                result['passed'] = bool(ref['quality_gate'] and tpr >= .1
                                        and tpr >= ref['ideal']['0.01']['tpr']*2/3)
            results.append(result)
        out['families'][family] = results
    out['passed'] = all(r[0]['passed'] for r in out['families'].values())
    out['cpu_seconds'] = time.process_time()-start
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'tokenizer', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
