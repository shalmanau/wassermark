"""Build an aggregate, reusable S103 profile with no article or input strings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import resource
import time

from research.meaning_lab.mine import TOKEN, DIGEST
from research.meaning_constructions.evidence import observations, SPANS
from wassermark.meaning_phrases import _VERSION, _make_index, _hits, _context
from .census import dump, SYN, NETS

NAMES = ("layout", "left", "right", "lw", "rw", "slot")
LIMITS = (40, 100, 100, 100, 100, 140)


@dataclass
class Profile:
    n: int = 0
    docs: int = 0
    positions: Counter = field(default_factory=Counter)
    data: list[Counter] = field(default_factory=lambda: [Counter() for _ in NAMES])

    def add(self, context, position):
        self.n += 1
        self.positions[position] += 1
        for counts, value in zip(self.data, context, strict=True):
            counts[value] += 1

    def compact(self):
        record = {"n": self.n, "docs": self.docs}
        for name, limit, counts in zip(NAMES, LIMITS, self.data, strict=True):
            minimum = 3 if name in ("lw", "rw") else 1
            record[name] = {k: v for k, v in counts.most_common(limit) if v >= minimum}
        return record


@dataclass
class Alignment:
    count: int = 0
    high: int = 0
    isolated: int = 0
    contexts: set = field(default_factory=set)
    slots: Counter = field(default_factory=Counter)
    layout: Counter = field(default_factory=Counter)

    def add(self, ctx, high, isolated):
        self.count += 1
        self.high += high
        self.isolated += isolated
        self.contexts.add((ctx[0], ctx[3], ctx[4]))
        self.slots[ctx[-1]] += 1
        self.layout[ctx[0]] += 1

    def compact(self):
        return dict(n=self.count, high=self.high, exact=self.isolated, contexts=len(self.contexts),
                    slot=dict(self.slots.most_common(45)), layout=dict(self.layout.most_common()))


def overlap(a: Counter, b: Counter):
    """Bhattacharyya coefficient and ordinary cosine of two count vectors."""
    if not a or not b:
        return [0., 0.]
    if len(a) > len(b):
        a, b = b, a
    z = [v*b[k] for k, v in a.items() if k in b]
    bc = sum(map(sqrt, z)) / sqrt(sum(a.values()) * sum(b.values()))
    cosine = sum(z) / sqrt(sum(x*x for x in a.values()) * sum(x*x for x in b.values()))
    return [round(bc, 5), round(cosine, 5)]


def collect(train, edges):
    forms = sorted({row[k] for row in edges for k in ("u", "v")})
    by_form = {f: i for i, f in enumerate(forms)}
    by_pair = {}
    neighbors = defaultdict(set)
    for i, row in enumerate(edges):
        for x, y, d in ((row["u"], row["v"], 0), (row["v"], row["u"], 1)):
            a, b = by_form[x], by_form[y]
            by_pair[a, b] = (i, d)
            neighbors[a].add(b)
    profiles = [Profile() for _ in forms]
    alignments = [(Alignment(), Alignment()) for _ in edges]
    index = _make_index(forms)
    seen = set()
    for row_number, (source, target, high) in enumerate(observations(train), 1):
        a = tuple(TOKEN.findall(source))
        hits = list(_hits(a, index))
        if not hits:
            continue
        src = sha256(source.encode()).digest()[:16]
        if src not in seen:
            seen.add(src)
            visited = set()
            for i, j, key in hits:
                profile = profiles[key]
                if key not in visited:
                    profile.docs += 1
                    visited.add(key)
                position = 0 if i == 0 else 4 if j == len(a) else 1+min(2, 3*i//len(a))
                profile.add(_context(a, i, j), position)
        b = tuple(TOKEN.findall(target))
        if not 4 <= min(len(a), len(b)) or max(len(a), len(b)) > 68:
            continue
        goals = {key for _, _, key in _hits(b, index)}
        if not any(neighbors[k] & goals for _, _, k in hits):
            continue
        # Same maximal replacements and immediate anchors as S87. Record
        # each directed edge at most once in one aligned sentence pair.
        observed = set()
        for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op != "replace" or max(j-i, l-k) > 4:
                continue
            if not ((i == k == 0 or i*k and a[i-1] == b[k-1]) and
                    (j == len(a) and l == len(b) or (j < len(a) and l < len(b) and a[j] == b[l]))):
                continue
            p = by_form.get(" ".join(a[i:j]))
            q = by_form.get(" ".join(b[k:l]))
            edge = by_pair.get((p, q))
            if edge is None or edge in observed:
                continue
            observed.add(edge)
            isolated = a[:i] == b[:k] and a[j:] == b[l:]
            alignments[edge[0]][edge[1]].add(_context(a, i, j), high, isolated)
        if row_number % 25000 == 0:
            print(row_number, round(time.process_time(), 1), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  flush=True)
    records = []
    for row, (direct, reverse) in zip(edges, alignments, strict=True):
        if (direct.count, reverse.count, direct.high+reverse.high) != (row["a"], row["b"], row["h"]):
            raise ValueError(f"Different alignment counts for {row['u']}, {row['v']}")
        p, q = (profiles[by_form[row[k]]] for k in ("u", "v"))
        pair = {key: overlap(x, y) for key, x, y in zip(NAMES, p.data, q.data, strict=True)}
        pair["position"] = overlap(p.positions, q.positions)
        pair["balance"] = round(min(p.n, q.n) / max(p.n, q.n), 5)
        pair["purity"] = round(min(row["a"]/row["out"][0], row["b"]/row["out"][1]), 5)
        pair["reciprocal"] = round(min(row["a"], row["b"])/max(row["a"], row["b"]), 5)
        pair["exact"] = round((direct.isolated+reverse.isolated)/(row["a"]+row["b"]), 5)
        records.append(dict(row, sim=pair, evidence=[direct.compact(), reverse.compact()]))
    return dict(version=_VERSION, train=DIGEST, spans=SPANS, synonyms=SYN, nets=[r[-1] for r in NETS],
                rows=row_number, native_unique_hits=len(seen), edges=records,
                forms={f: p.compact() for f, p in zip(forms, profiles, strict=True)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "census", "output", "summary"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    start = time.process_time()
    result = collect(opt.train, json.loads(opt.census.read_bytes()))
    raw = (json.dumps(result, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
    opt.output.write_bytes(raw)
    small = dict(sha256=sha256(raw).hexdigest(), bytes=len(raw), rows=result["rows"],
                 native_unique_hits=result["native_unique_hits"], forms=len(result["forms"]),
                 edges=len(result["edges"]), seconds=round(time.process_time()-start, 3),
                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(opt.summary, small)
    print(small)
