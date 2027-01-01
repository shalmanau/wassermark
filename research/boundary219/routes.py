"""Use the upper four running bits to decide whether to consume the next line."""

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

from research.landmark214.check import restrict
from research.landmark214.graph import Multi, local_boundary, separated
from research.landmark214.observation import code
from research.landmark214.walks import next_parts
from research.mixtures212.probe import Variant, project
from research.mixtures212.voices import entries
from wassermark.meaning_editor import _END, sentences


def lines(text):
    return [s for s in re.split(r"[\r\n]+", text) if s.strip()]


def shadow(s):
    """Prevent a stray final straight quote from opening a new cross-row lock."""
    at_end = {m.end() - 1 for m in _END.finditer(s) if s[m.end() - 1] == '"'}
    pending = False
    out = []
    for i, c in enumerate(s):
        if c == '"':
            if not pending and i in at_end:
                c = "'"
            else:
                pending = not pending
        out.append(c)
    return "".join(out)


def parts(s):
    """Use shadow offsets for segmentation. Send the original words and marks to F."""
    return [" ".join(s[a : a + len(q)].split()) for a, q in sentences(shadow(s))]


def shadow_doc(doc):
    """Compose the local views. Skipped lines need not end in a reset state."""
    rows = []
    text = [doc["text"][: doc["rows"][0]["start"]]] if doc["rows"] else []
    for r, (items, gap, _) in zip(doc["rows"], entries(doc), strict=True):
        vs = [dict(v, text=shadow(v["text"]), after=shadow(v["after"])) for v in items]
        rows.append(dict(r, values=vs))
        text.extend((vs[0]["text"], gap))
    return dict(doc, text="".join(text), rows=rows)


def compatible(doc, viewed, groups):
    """A reset after either version makes each local shadow context-free."""
    out = []
    for (vs, gap, last), row, group in zip(
        entries(doc), viewed["rows"], groups, strict=True
    ):
        keep = []
        for v in group:
            view = row["values"][v.j]
            if all(
                view[k].count('"') % 2 == 0
                and local_boundary(view[k], gap, last)
                and parts(vs[v.j][k]) == next_parts(vs[v.j][k])
                for k in ("text", "after")
            ):
                keep.append(v)
        out.append(keep)
    return out


@lru_cache(maxsize=4096)
def omit(index, high):
    # Line zero is the mandatory starting line.
    return index > 0 and code(f"line219/{index}/{high}") % 8 == 0


def read(text, F, width):
    """Public deterministic reader. Skipped text never enters F."""
    reader = Multi(F, 9, "cycle")
    total = 0
    skipped = []
    for i, line in enumerate(lines(text)):
        if omit(i, (total >> width) & 15):
            skipped.append(i)
            continue
        for s in parts(line):
            x = reader.start(s)
            if x is None:
                return None, skipped, reader.calls
            total ^= x
    return total % (1 << width), skipped, reader.calls


def bounds(doc):
    first = 0
    for j, (items, gap, last) in enumerate(entries(doc)):
        for v in items:
            for key in ("text", "after"):
                if not v[key].strip() or re.search(r"[\r\n]", v[key]):
                    raise ValueError("The fixed line partition must be preserved")
        if last or re.search(r"[\r\n]", gap):
            yield first, j + 1
            first = j + 1


def stable(doc, groups, width):
    rows = [[v for v in g if not v.drift] for g in project(groups, width)]
    return restrict(doc, rows)


def certify(doc, selected, skipped):
    """Check all included lines without imposing sentence boundaries on omissions."""
    doc = shadow_doc(doc)
    for i, (start, end) in enumerate(bounds(doc)):
        if i in skipped:
            if any(v.j for v in selected[start:end]):
                return False
            continue
        rows = doc["rows"][start:end]
        a = rows[0]["start"]
        b = rows[-1]["start"] + len(rows[-1]["values"][0]["text"])
        part = dict(
            text=doc["text"][a:b],
            rows=[dict(r, start=r["start"] - a) for r in rows],
        )
        if not separated(part, selected[start:end]):
            return False
    return True


@dataclass
class Result:
    costs: np.ndarray
    back: object

    @property
    def reached(self):
        return int((self.costs < INF).sum())


INF = 32767


def compact(row):
    """Keep the original when it has the same label as an edit."""
    by_label = {}
    for v in sorted(row, key=lambda x: (x.j != 0, x.cost, x.j)):
        by_label.setdefault(v.original, v)
    return list(by_label.values())


def solve(groups, ranges, width):
    """Exact minimum edit count. Input labels already have width+4 bits."""
    if not 1 <= width <= 16 or len(groups) >= INF:
        raise ValueError("Unsupported table size")
    n = 1 << width
    domain = np.arange(16 * n, dtype=np.int32)
    cost = np.full(16 * n, INF, dtype=np.uint16)
    cost[0] = 0
    trail = []
    for i, (a, b) in enumerate(ranges):
        skip = np.array([omit(i, h) for h in range(16)], dtype=bool)
        before = cost
        cost = before.copy()
        cost.reshape(16, n)[skip] = INF
        trace = []
        fixed = 0
        changes = 0
        if all(groups[a:b]):
            for pos in range(a, b):
                group = compact(groups[pos])
                if len(group) == 1:
                    fixed ^= group[0].original
                    changes += int(group[0].j != 0)
                    trace.append((pos, group, None))
                    continue
                if len(group) > 256:
                    raise ValueError("Too many options")
                take = np.zeros(len(domain), dtype=np.uint8)
                step = np.full_like(cost, INF)
                for j, v in enumerate(group):
                    alternative = cost[domain ^ v.original] + (v.j != 0)
                    better = alternative < step
                    take[better] = j
                    np.minimum(step, alternative, out=step)
                trace.append((pos, group, take))
                cost = step
            if fixed or changes:
                cost = np.minimum(cost[domain ^ fixed] + changes, INF)
        else:
            cost.fill(INF)
        bypass = (before < cost).reshape(16, n)
        bypass[~skip] = False
        use = bypass.ravel()
        cost[use] = before[use]
        trail.append((np.packbits(use, bitorder="little"), trace))
        if not np.any(cost < INF):
            break
    matrix = cost.reshape(16, n)
    best = matrix.min(axis=0)

    def back(target):
        if best[target] == INF:
            return None
        x = (int(matrix[:, target].argmin()) << width) | target
        selected = [Variant(0, 0, 0, 0)] * len(groups)
        skipped = []
        for i in reversed(range(len(trail))):
            bypass, trace = trail[i]
            if (int(bypass[x >> 3]) >> (x & 7)) & 1:
                skipped.append(i)
                continue
            for pos, group, take in trace:
                if take is None:
                    selected[pos] = group[0]
                    x ^= group[0].original
            for pos, group, take in reversed(trace):
                if take is not None:
                    v = group[int(take[x])]
                    selected[pos] = v
                    x ^= v.original
        assert x == 0
        assert sum(v.j != 0 for v in selected) == best[target]
        return selected, skipped[::-1]

    return Result(best, back)
