"""Ablate node and edge terms on fixed, previously generated alternative banks."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean, median

from wassermark.meaning_boundary import columns
from wassermark.meaning_junction import PIVOTS, TYPES, Junction, symbol
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_select import capacity
from wassermark.meaning_skeleton import Skeleton
from wassermark.meaning_text import SEED, Edit, _digest, _pieces, _Profile

SETS = {
    "dev": [("dev", "precA0"), ("wiki-extra", "precA1"), ("gazeta", "precA2")],
    "monitor": [("precision", "precisionFinal")],
    "train": [("lettersTest", "lettersFinal"), ("holdoutSecond", "checkFinal")],
    "test": [("independent", "rep193-*")],
    "news": [("press186", "news189")],
}


def data(root, cohort, cache=None):
    if cache and (cache / (cohort + ".jsonl")).exists():
        for d in map(json.loads, (cache / (cohort + ".jsonl")).open()):
            yield d["id"], d["text"], tuple(Edit(**v) for v in d["edits"])
        return
    keep = []
    for src, bankfolder in SETS[cohort]:
        for row in map(json.loads, (root / (src + ".jsonl")).open()):
            did, text = row["id"], row["text"]
            files = list(root.glob(bankfolder + "/" + str(did) + ".bank"))
            if len(files) != 1:
                raise ValueError(f"Check cached alternatives {did} {files}")
            pools = json.loads(files[0].read_bytes())
            edits = safe_bank(
                text, prepare(text, (Edit(**v) for group in pools.values() for v in group))
            )
            keep.append(
                json.dumps(
                    dict(id=did, text=text, edits=[e.__dict__ for e in edits]), ensure_ascii=False
                )
            )
            yield did, text, edits
    if cache:
        (cache / (cohort + ".jsonl")).write_text("\n".join(keep) + "\n")


def distortions(p, did, n=16, content=False):
    """Single word deletions, substitutions and insertions within groups."""
    rng = Random(194002 + int(did))
    T = p.tokens
    sizes = Counter(p.groups)
    pool = [j for j, t in enumerate(T) if t.isalpha() and (not content or len(t) > 3)]
    choices = [j for j in pool if sizes[p.groups[j]] >= 2]
    for j in rng.sample(choices, min(n, len(choices))):
        substitute = rng.choice(pool)
        while T[substitute] == T[j]:
            substitute = rng.choice(pool)
        yield j, T[substitute]


def neighbors(p, j):
    t = p.tokens
    left = t[j - 1] if j and p.groups[j - 1] == p.groups[j] else ""
    right = t[j + 1] if j + 1 < len(t) and p.groups[j + 1] == p.groups[j] else ""
    return left, t[j], right


def preserved(profile, points):
    good = []
    links = profile._links
    for j, sub in points:
        l, w, r = neighbors(profile.p, j)
        val = links(l, (w,), r)
        good.append([val == links(l, q, r) for q in ((), (sub,), (sub, w))])
    return [mean(a) for a in zip(*good)]


def node(w):
    if w in TYPES or not w:
        return w
    if w.isnumeric():
        return "#"
    return "*"


class Trial(Skeleton):
    def __init__(self, p, style):
        super().__init__(p)
        self.style = style

    @lru_cache(maxsize=16384)
    def edge(self, a, b):
        mode = self.style
        if mode == "null":
            return (a, b) if a in PIVOTS or b in PIVOTS else (symbol(a), symbol(b))
        u, v = node(a), node(b)
        if mode == "start":
            if not a or b in PIVOTS:
                return (a, b)
            if u == "*" or v == "*":
                return (None, v) if v != "*" else None
        if mode in ("right", "both", "node"):
            if mode == "both" and a in PIVOTS or mode != "node" and b in PIVOTS:
                return (a, b)
            return (None, v) if v != "*" else None
        if mode in ("marker", "left", "rare"):
            if b in PIVOTS or mode == "marker" and a in PIVOTS:
                return a, b
            if mode == "rare" and u != "*" and v == "*":
                return None
        if mode in ("marker", "left", "rare", "bare", "start"):
            return u, v
        raise KeyError(mode)

    def _links(self, left, seq, right):
        val = 0
        for word in (*seq, right):
            pair = self.edge(left, word)
            if pair and pair != ("*", "*"):
                val ^= _digest(self.key, repr(pair).encode())
            left = word
        return val


def models():
    return dict(
        raw=lambda p: _Profile(p, False, SEED),
        h=Skeleton,
        j=Junction,
        **{
            s: lambda p, style=s: Trial(p, style)
            for s in ("null", "bare", "marker", "left", "rare", "start", "node", "right", "both")
        },
    )


def evaluate(rows, factories, width=44):
    report = {}
    for tag, model in factories.items():
        stats = []
        for did, t, edits in rows:
            p = _pieces(t)
            profile = model(p)
            ops, variants = columns(profile, edits, width)
            cap = capacity(ops)
            changed = preserved(profile, distortions(p, did))
            content = preserved(profile, distortions(p, did, content=True))
            stats.append(
                dict(id=did, cap=round(cap, 3), all=changed, content=content, projected=len(ops))
            )
            if isinstance(profile, Trial):
                profile.edge.cache_clear()
        report[tag] = stats
        print(
            tag,
            "median",
            round(median(x["cap"] for x in stats), 2),
            "mean",
            round(mean(x["cap"] for x in stats), 2),
            "all",
            [round(mean(v), 3) for v in zip(*(x["all"] for x in stats))],
            "long",
            [round(mean(v), 3) for v in zip(*(x["content"] for x in stats))],
            "reach",
            sum(x["cap"] >= width for x in stats),
            flush=True,
        )
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--cohort", default="dev")
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = list(data(args.root, args.cohort, args.out))
    (args.out / (args.cohort + "-pilot.json")).write_text(json.dumps(evaluate(rows, models())))
