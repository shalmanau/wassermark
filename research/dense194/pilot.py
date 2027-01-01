"""Diagnostic upper bound on constituent movements. Not an editorial model."""

import sys
import json
from pathlib import Path
from collections import Counter
from time import perf_counter

from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_constructions import _frozen
from wassermark.meaning_flex import _RUS, _SKIP, _SCOPE
from wassermark.meaning_linearize import _windows, _topology, _complex
from wassermark.meaning_native import _protected_blocks, prepare, safe_bank
from wassermark.meaning_syntax import _load, _TOKEN, _spell, _aligned, parse_session
from wassermark.meaning_text import Edit
from wassermark.meaning_boundary import bound
from .baselines import dataset

ROLES = {
    "nsubj": "S",
    "obj": "O",
    "iobj": "D",
    "H": "V",
    "obl": "M",
    "advmod": "A",
    "xcomp": "X",
    "aux": "U",
    "cop": "U",
}


def moves(row):
    n = len(row)
    for i in range(n):
        for j in range(i + 2, min(n, i + 5) + 1):
            segment = row[i:j]
            if any(u.role not in ROLES for u in segment):
                continue
            if len(segment) > 2 and "H" not in [u.role for u in segment]:
                continue
            for k in range(i + 1, j):
                if min(j - k, k - i) > 1:
                    continue
                yield i, j, (*range(k, j), *range(i, k))
            if j - i == 3 and row[i + 1].role == "H":
                yield i, j, (i + 2, i + 1, i)


def candidates(t, lock):
    fan, spans = _topology(t)
    for h, row in _windows(t, fan, spans):
        if t[h].pos not in ("VERB", "ADJ", "NOUN"):
            continue
        row = _complex(t, row)
        if "H" not in [u.role for u in row]:
            continue
        for i, j, keys in moves(row):
            a, b = row[i].start, row[j - 1].stop
            if b - a > 17 or lock.intersection(range(a, b)):
                continue
            if any(
                x.pos in ("PUNCT", "SCONJ", "PART", "CCONJ") or _SCOPE.fullmatch(x.word) for x in t[a:b]
            ):
                continue
            if a and t[a - 1].pos in ("DET", "ADJ", "PART", "ADP"):
                continue
            if b < len(t) and t[b].pos == "PART":
                continue
            old = "".join(ROLES[u.role] for u in row[i:j])
            new = "".join(ROLES[row[k].role] for k in keys)
            order = (
                *range(a),
                *(z for k in keys for z in range(row[k].start, row[k].stop)),
                *range(b, len(t)),
            )
            yield order, old + "-" + new, h


def pilot(text, folder, base):
    parser = _load("ru", (folder / "parser").resolve())
    block = _protected_blocks(text)
    examples = {}
    for off, s in sentences(text):
        if len(s) > 1100 or not _RUS.search(s) or _SKIP.search(s):
            continue
        spans = tuple(_TOKEN.finditer(s))
        seq = tuple(m[0] for m in spans)
        if not 4 <= len(seq) <= 100 or seq[-1] in "?!" or (lock := _frozen(seq)) is None:
            continue
        t = parser.parse(seq)
        if not t:
            continue
        for order, kind, h in candidates(t, lock):
            target = _spell(t, spans, order)
            e = local_edit(s, target, off, "expand-" + kind, 1.5)
            if not e or any(block[e.start : e.end]) or (e.start, e.end, e.text) in base:
                continue
            u = parser.parse(tuple(_TOKEN.findall(target)))
            if not u or not _aligned(t, u, order):
                continue
            examples[e] = (off, s, target, t[h].word)
    return examples


def run(folder, inp, base, out):
    log = Counter()
    n = 0
    with out.open("w") as f:
        for doc, text in dataset(inp):
            old = [Edit(**e) for e in json.loads((base / (doc + ".json")).read_text())["bank"]]
            tic = perf_counter()
            with parse_session():
                examples = pilot(text, folder, {(e.start, e.end, e.text) for e in old})
            new = safe_bank(text, prepare(text, examples, compose=False))
            n += len(new)
            for e in new:
                k = e.kind.split("-", 1)[1]
                log[k] += 1
                orig = next(
                    key
                    for key in examples
                    if (e.start, e.end, e.text.casefold()) == (key.start, key.end, key.text.casefold())
                )
                off, s, target, h = examples[orig]
                print(json.dumps([doc, off, e.start, e.end, k, s, target, h], ensure_ascii=False), file=f)
            print(
                doc,
                round(perf_counter() - tic, 2),
                len(new),
                round(bound(text, old), 1),
                round(bound(text, old + list(new)) - bound(text, old), 1),
                flush=True,
            )
    print(n, log.most_common(45))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
