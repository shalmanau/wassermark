"""Exploratory ceiling for any nonempty subset of eight token classes."""

from hashlib import sha256
import json
from operator import xor
from pathlib import Path
import sys

from research.meaning_teacher.evaluate import docs, valid
from wassermark.meaning_text import Edit, words
from wassermark.word_payload import BinaryBasis

from .channel import ADJECTIVE, ADVERB, MorphBag, Morphology, RUSSIAN
from .measure import GROUPS, HERE, attempt, digest, read_json

REFERENCE = {1: "noun", 3: "nominal", 12: "verb", 30: "predicate", 31: "content", 255: "lemma"}


def tag_group(pos):
    if pos == "NOUN":
        return 1
    if pos in ADJECTIVE:
        return 2
    if pos in ("VERB", "INFN"):
        return 4
    if pos in ("PRTF", "PRTS", "GRND"):
        return 8
    if pos in ADVERB:
        return 16
    if pos in ("NPRO", "NUMR"):
        return 32
    return 64


class SubsetMorphology(Morphology):
    def __init__(self):
        super().__init__()
        self.tagged = {}

    def transform(self, seq, mode):
        for word in seq:
            if word not in self.tagged:
                token, pos = self.first(word)
                self.tagged[word] = (token, tag_group(pos) if RUSSIAN.fullmatch(word) else 128)
            token, group = self.tagged[word]
            if group & mode:
                yield token


def load_clean(work, primary):
    records = {w["id"]: w for w in primary["clean_writes"]}
    originals = {}
    for doc in docs(work):
        name, source = doc["id"], doc["text"]
        row = records[name]
        path = work / GROUPS[row["group"]][0] / (name + ".json")
        assert sha256(path.read_bytes()).hexdigest() == row["proposals_sha256"]
        proposals = [Edit(**item) for item in read_json(path)]
        edits = [e for e in proposals if valid(source, e)]
        assert len(edits) == row["valid"]
        originals[name] = (source, edits, row)
    return originals


def load_changed(work, primary):
    old = {}
    references = read_json(HERE.parent / "meaning_copyedit/result.json")["rows"]
    for row in primary["old_pairs"]:
        if not row.get("changed"):
            continue
        index = row["index"]
        ref = references[index]
        file = f"{index:03}.txt"
        a = (work / "proofread" / file).read_text(encoding="utf-8")
        b = (work / "proofread-out" / file).read_text(encoding="utf-8")
        assert (digest(a), digest(b)) == (ref["original"], ref["edited"])
        old[row["method"], row["id"]] = (a, b, row)
    return old


def combinations(origin, contributions):
    """Subset sums by mask. A coordinate may be a bit vector or a set of odd tokens."""
    values = [origin]
    for contribution in contributions:
        values += [tuple(map(xor, item, contribution)) for item in values]
    return values


def possible(codecs, source, edits, message):
    # Each class contributes linearly, except the public shift and message
    # which occur exactly once for every mask, including the empty mask.
    constant = codecs[0].problem("", (), message)[1]
    layers = []
    for codec in codecs:
        _, target, choices, kept = codec.problem(source, edits, message)
        delta = {edit: opt.delta for edit, opt in zip(kept, choices, strict=True)}
        layers.append((target ^ constant, *(delta.get(e, 0) for e in edits)))
    for target, *changes in combinations((constant,) + (0,) * len(edits), layers):
        space = BinaryBasis()
        for i, change in enumerate(changes):
            space.add(change, i)
        yield not space.reduce(target)[0]


def noise_by_mask(codecs, a, b):
    before, after = words(a), words(b)
    layers = [(c.odd(a) ^ c.odd(b), c.bits(before) ^ c.bits(after)) for c in codecs]
    for odd, bits in combinations((set(), 0), layers):
        yield dict(parity=len(odd), flips=bits.bit_count())


def check_masks(clean, changed, methods, morph, message, t):
    codecs = [MorphBag(t, 1 << i, morph) for i in range(8)]
    rows = [dict(mask=mask, in_span=[], matches={m: {"parity": [], "flips": []} for m in methods})
            for mask in range(256)]
    for name, (source, edits, row) in clean.items():
        eligible = list(possible(codecs, source, edits, message))
        for mask, ok in enumerate(eligible):
            if mask in REFERENCE:
                assert ok != row["modes"][REFERENCE[mask]]["outside_span"]
            if ok:
                rows[mask]["in_span"].append(name)
        for method in methods:
            if (method, name) not in changed:
                continue
            a, b, pair = changed[method, name]
            for mask, noise in enumerate(noise_by_mask(codecs, a, b)):
                if mask in REFERENCE:
                    assert noise == pair["modes"][REFERENCE[mask]]
                if eligible[mask]:
                    for k, n in noise.items():
                        if n <= t:
                            rows[mask]["matches"][method][k].append(name)
    return rows[1:]


def ceiling(rows, method, field):
    sets = {row["mask"]: set(row["matches"][method][field]) for row in rows}
    return dict(max_one_mask=max(map(len, sets.values())),
                union=sorted(set.union(*sets.values())))


def explore(work):
    primary = read_json(HERE / "result.json")
    originals = load_clean(work, primary)
    changed = load_changed(work, primary)
    morph = SubsetMorphology()
    groups = {}
    for group, (_, profile, t, message, _, total) in GROUPS.items():
        methods = (profile, "ordinary")
        clean = {name: item for name, item in originals.items() if item[2]["group"] == group}
        assert len(clean) == total
        rows = check_masks(clean, changed, methods, morph, message, t)
        summary = {m: {f: ceiling(rows, m, f) for f in ("parity", "flips")} for m in methods}
        # Only if a *necessary* condition is met, try the fixed S134 selector.
        trials = []
        for row in rows:
            eligible = row["matches"][profile]["flips"]
            if len(eligible) * 2 < total:
                continue
            mask = row["mask"]
            codec = MorphBag(t, mask, morph)
            reader = MorphBag(t, mask, SubsetMorphology())
            attempts = {name: attempt(codec, reader, s, choices, message)
                        for name, (s, choices, _) in clean.items()}
            overlap = [name for name in eligible if attempts[name]["outcome"] == "written"]
            trials.append(dict(mask=mask, writes=attempts, overlap=overlap))
        groups[group] = dict(summary=summary, trials=trials, rows=rows)
        print(group, summary, "tested masks:", len(trials), flush=True)
    return groups


if __name__ == "__main__":
    result = explore(Path(sys.argv[1]))
    (HERE / "sensitivity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
