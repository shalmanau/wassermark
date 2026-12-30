"""Reproduce the S95 pilot on the S84 snapshot and independently frozen S89-E edits."""
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from string import ascii_lowercase
from time import process_time

from research.meaning_joint.editor import unpack, EDITS
from research.meaning_joint.prepare import tidy
from research.meaning_lab.ceiling import values
from research.meaning_prior.prepare import CORPUS_SHA
from wassermark import meaning_text as old
from wassermark.meaning_repair import _Sketch, decode, encode, guards, LEVELS
from wassermark.meaning_select import capacity, select

EDITOR_SHA = '0a68b1643fdca1db377a5b0583761f294df63d554c8854560dab4a5a07c47c6b'
LETTERS = {'en': ascii_lowercase, 'ru': ''.join(chr(i) for i in range(ord('а'), ord('я') + 1))}
KINDS = ('raw', 'set', 'min1', 'min2')
RANKS = ('direct', 'top1', 'top3', 'top7')


def damage(text, lang, rng):
    """Use exactly the same corruption sites for all projections."""
    letters = LETTERS[lang]
    p = old._pieces(text)
    counts = Counter(p.tokens)
    sites = [i for i, t in enumerate(p.tokens)
             if 4 <= len(t) <= 24 and set(t) <= set(letters)]
    for i in rng.sample(sites, min(12, len(sites))):
        word = p.tokens[i]
        j = rng.randrange(len(word))
        k = rng.randrange(len(word)+1)
        swaps = [a for a in range(len(word)-1) if word[a] != word[a+1]]
        options = {
            'double': word[:j] + word[j] + word[j:],
            'substitute': word[:j] + rng.choice(letters.replace(word[j], '')) + word[j+1:],
            'insert': word[:k] + rng.choice(letters) + word[k:],
            'delete': word[:j] + word[j+1:],
            'repeat_word': word + ' ' + word,
            'replace_word': rng.choice([p.tokens[h] for h in sites if p.tokens[h] != word]),
            'delete_word': '',
        }
        if swaps:
            a = rng.choice(swaps)
            options['swap'] = word[:a] + word[a+1] + word[a] + word[a+2:]
        for name, alt in options.items():
            yield name, counts[word] > 1, text[:p.starts[i]] + alt + text[p.ends[i]:]


def survival(docs):
    rng = Random(9501)
    out = defaultdict(lambda: defaultdict(Counter))
    for doc in docs:
        text = ' '.join(doc['sentences'])
        p = old._pieces(text)
        ref = {k: _Sketch(p, kind=k).value() for k in KINDS}
        ref_b = old._Profile(p, False, old.SEED).value()
        for name, repeated, broken in damage(text, doc['lang'], rng):
            damaged = old._pieces(broken)
            s = Counter(n=1, same_n=int(p.n == damaged.n))
            s['B'] = int(ref_b == old._Profile(damaged, False, old.SEED).value())
            for kind in KINDS:
                sketch = _Sketch(damaged, kind=kind)
                delta = sketch.value() ^ ref[kind]
                s[kind] = int(not delta)
            # KINDS ends in the single deployed experimental projection.
            assert sketch.kind == 'min2'
            rank = (next((r for r, d in enumerate(sketch.corrections(), 1)
                          if d == delta), 99) if delta else 0)
            for label, top in zip(RANKS, LEVELS, strict=True):
                s[label] = int(rank <= top)
            out[doc['lang']][name].update(s)
            if repeated:
                out[doc['lang'] + '_repeated'][name].update(s)
        print('survival', doc['id'], flush=True)
    return out


def _edits(doc, proposals):
    sentences = list(map(tidy, doc['sentences']))
    text = ' '.join(sentences)
    edits = []
    offset = 0
    for original, group in zip(sentences, proposals):
        for proposal in group:
            edit = values(text, original, proposal, offset, 'S89-E')
            if edit:
                edits.append(edit)
        offset += len(original)+1
    return text, edits


class _Sentence(old._Profile):
    """Make both pre- and post-fix interval conventions independent of checkout."""

    def __init__(self, p, fixed):
        super().__init__(p, True, old.SEED)
        self.fixed = fixed

    def delta(self, edit):
        result = super().delta(edit)
        if result is None:
            return None
        a, _, delta = result
        b = bisect_left(self.p.ends, edit.end) + 1
        boundary = b == len(self.p.tokens) or self.p.groups[b] != self.p.groups[a]
        return a, b if self.fixed and boundary else b+1, delta


def _encode_a(text, message, edits, profile):
    value, size = old.serialize(message)
    width = size + profile.check
    options, variants = old._options(profile.p, profile, edits, width)
    if width > old.BITS*profile.p.n or capacity(options) + 5.0 < width:
        return None
    target = ((value << profile.check) ^ profile.value()) & ((1 << width)-1)
    indices = select(options, target, width)
    if indices is None:
        return None
    chosen = tuple(sorted((variants[i] for i in indices), key=lambda x: x.start))
    result = old.apply(text, chosen)
    if old.decode(result) == old.Decoded(message, True):
        return old.Encoded(result, chosen, True, width)
    return None


def writes(docs, times):
    assert sha256(EDITS.read_bytes()).hexdigest() == EDITOR_SHA
    changes = unpack(docs)
    out = []
    rng = Random(9501)
    trials = [('A', 0), ('A+', 0), ('B', 0), ('raw', 0)] + [('min2', x) for x in LEVELS]
    for doc in docs:
        if doc['id'] not in changes:
            continue
        proposals = changes[doc['id']]
        text, edits = _edits(doc, proposals)
        p = old._pieces(text)
        result = dict(id=doc['id'], n=p.n, words=len(p.tokens), guards=guards(p.n),
                      full=old.check_width(p.n, True), source_options=sum(map(len, proposals)),
                      spans=len(edits), projected={}, written={}, attacks={})
        profiles = {'A': _Sentence(p, False), 'A+': _Sentence(p, True),
                    'B': old._Profile(p, False, old.SEED)}
        profiles.update({k: _Sketch(p, kind=k) for k in KINDS})
        for name, profile in profiles.items():
            choices, _ = old._options(p, profile, edits, old.WIDTH)
            result['projected'][name] = dict(count=len(choices), bits=round(capacity(choices), 4))
        for message in ('5', 'h', 'Я', 'hu'):
            row = result['written'][message] = {}
            for mode, level in trials:
                name = mode if mode != 'min2' else 'C' + str(level)
                start = process_time()
                if mode in ('A', 'A+'):
                    packet = _encode_a(text, message, edits, profiles[mode])
                elif mode == 'B':
                    packet = old.encode(text, message, edits, protect=False)
                else:
                    packet = encode(text, message, edits, kind=mode, level=level)
                times['write_ms'].append(1000*(process_time()-start))
                row[name] = None
                if packet is None:
                    continue
                actual = decode(packet.text, kind='raw' if mode == 'raw' else 'min2')
                assert actual and actual.message == message and not actual.corrected
                assert packet.text == old.apply(text, packet.edits)
                row[name] = dict(width=packet.width, edits=len(packet.edits),
                                 cost=round(sum(x.cost for x in packet.edits), 3))
                if name == 'C0' and not result['attacks']:
                    result['attacked_message'] = message
                    attacks = result['attacks'] = defaultdict(Counter)
                    for kind, _, observed in damage(packet.text, doc['lang'], rng):
                        start = process_time()
                        read = decode(observed)
                        times['read_ms'].append(1000*(process_time()-start))
                        state = ('miss' if read is None else 'wrong' if read.message != message
                                 else 'list' if read.rank else 'direct')
                        attacks[kind][state] += 1
        print(result['id'], result['n'], result['projected'], flush=True)
        for msg, row in result['written'].items():
            print(msg, [k for k, v in row.items() if v], flush=True)
        out.append(result)
    return out


def _bound(n):
    ga = old.check_width(n, True)
    g0, g1, g3, g7 = guards(n)
    return (Fraction(63*n+1, 1 << ga) + Fraction(1, 1 << old.CHECK)
            + Fraction(1, 1 << g0) + Fraction(1, 1 << g1)
            + Fraction(2, 1 << g3) + Fraction(4, 1 << g7))


def null(docs, times):
    peak, where = max((_bound(n), n) for n in range(1, 30_001))
    assert peak <= Fraction(1, 1000)
    rng = Random(9502)
    counts = Counter()
    table = []
    for doc in docs:
        text = ' '.join(doc['sentences'])
        start = process_time()
        public_hit = decode(text) is not None
        times['public_read_ms'].append(1000*(process_time()-start))
        counts['public_hits'] += int(public_hit)
        p = old._pieces(text)
        a = old._Profile(p, True, old.SEED)
        b = old._Profile(p, False, old.SEED)
        c = _Sketch(p)
        fixes = tuple(c.corrections())
        # Fixed measurements, independent shifts. Run the actual read paths.
        av, bv, cv = a.value() ^ a.offset, b.value() ^ b.offset, c.value() ^ c.offset
        a.value = lambda: av ^ a.offset
        b.value = lambda: bv ^ b.offset
        c.value = lambda: cv ^ c.offset
        c.corrections = lambda: iter(fixes)
        hits = Counter()
        for _ in range(5000):
            a.offset, b.offset, c.offset = (rng.getrandbits(old.WIDTH) for _ in range(3))
            if a.read():
                hits['A'] += 1
            elif b.read():
                hits['B'] += 1
            elif (hit := c.read()):
                hits['C_list' if hit.rank else 'C_direct'] += 1
        table.append(dict(id=doc['id'], n=p.n, candidates=len(fixes), hits=hits,
                          upper=float(_bound(p.n)), public=public_hit))
        counts.update(hits)
    return dict(peak=float(peak), where=where, observations=5000*len(docs),
                public=len(docs), counts=counts, by_document=table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('parts', nargs='*')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.corpus.read_bytes()
    assert sha256(raw).hexdigest() == CORPUS_SHA
    docs = json.loads(raw)
    times = defaultdict(list)

    def save(name, value):
        path = args.output / (name + '.json')
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

    for name in (args.parts or ['writes', 'survival', 'null']):
        start = process_time()
        value = {'writes': lambda: writes(docs, times), 'survival': lambda: survival(docs),
                 'null': lambda: null(docs, times)}[name]()
        save(name, value)
        print(name, round(process_time()-start, 3), 'CPU seconds', flush=True)
    if times:
        save('timing', {k: dict(n=len(seq), median=round(median(seq), 3),
                                max=round(max(seq), 3)) for k, seq in times.items()})


if __name__ == '__main__':
    main()
