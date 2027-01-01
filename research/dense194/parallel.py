"""Diagnostic typed coordination equivalence under a change of the first edge."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

from wassermark.meaning_flex import (
    _COORD_RISK,
    _LATER_ORDINAL,
    _LINKED_ORDER,
    _coord_ordered,
    _MONTHS,
    _SEASONS,
    _TIME_NOUN,
    _RUS,
    _SKIP,
    _SCOPE,
)
from wassermark.meaning_constructions import _role, _feat, _frozen
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_syntax import _TOKEN, _load, _spell
from wassermark.meaning_native import _span_key, prepare, safe_bank, _protected_blocks
from wassermark.meaning_linearize import _topology
from wassermark.meaning_text import Edit
from wassermark.meaning_boundary import bound
from .baselines import dataset

_EXCLUDED = {
    "между",
    "оба",
    "ни",
    "другой",
    "прочий",
    "иной",
    "следующий",
    "первый",
    "последний",
    "подобный",
    "весь",
    "остальной",
    "наш",
    "соответственный",
    "общий",
    "каждый",
}
_ROLES = {"obj", "iobj", "nsubj", "nmod", "obl", "amod"}


def pair(t, fan, spans):
    for i, c in enumerate(t):
        if i < 1 or c.rel != "cc" or c.word not in ("и", "или", "либо") or c.head <= i:
            continue
        j = c.head
        right = t[j]
        k = right.head
        if not (0 <= k < i and right.rel == "conj" and spans[k] and spans[j]):
            continue
        left = t[k]
        if _role(left) not in _ROLES or left.head < 0:
            continue
        if left.pos not in ("ADJ", "NOUN", "PROPN") or left.pos != right.pos:
            continue
        if not _feat(left, "Case") or _feat(left, "Case") != _feat(right, "Case"):
            continue
        if _role(left) == "nsubj" and _feat(t[left.head], "Number") != "Plur":
            continue
        if left.pos == "ADJ" and left.feats != right.feats:
            continue
        if [p for p in fan[k] if t[p].rel == "conj"] != [j] or any(t[p].rel == "conj" for p in fan[j]):
            continue
        a, b = spans[k]
        d, h = spans[j]
        if d != i or not b == h:
            continue
        while a < k and t[a].word == ",":
            a += 1
        while b > j + 1 and t[b - 1].word in (",", ".", ";"):
            b -= 1
        if b - a > 15 or min(i - a, b - i - 1) < 1:
            continue
        if a and (
            t[a - 1].pos in ("PART", "DET", "ADP", "NUM", "ADJ", "PROPN")
            or t[a - 1].word in ("/", "-", "—", "–")
        ):
            continue
        if (
            b == len(t)
            or t[b].pos in ("NUM", "PROPN", "ADJ", "DET", "PART")
            or left.pos != "ADJ"
            and t[b].pos == "NOUN"
        ):
            continue
        if b < len(t) and t[b].word in ("и", "или", "либо", "-", "–", "—", ":", "«", "("):
            continue
        if any(
            n.lemma in _TIME_NOUN | _MONTHS | _SEASONS | _EXCLUDED or _SCOPE.fullmatch(n.word)
            for n in t[max(0, a - 3) : b]
        ):
            continue
        if any(
            n.pos not in ("NOUN", "PROPN", "ADJ", "ADP")
            or _role(n) in ("appos", "nummod", "flat", "fixed")
            for n in t[a:i] + t[i + 1 : b]
        ):
            continue
        if any(n.word.istitle() and n.pos != "PROPN" for n in t[a + 1 : b]):
            continue
        prep = i > 1 and t[a].pos == "ADP"
        rp = t[i + 1].pos == "ADP"
        if rp and not (prep and t[a].word.lower() == t[i + 1].word):
            continue
        if prep and not rp:
            if t[a].lemma in ("с", "о", "об", "в", "во", "к") and t[a].word.lower()[-1] == "о":
                continue
            a += 1
        if a == i:
            continue
        if _coord_ordered(t, ((a, i, k), (i + 1, b, j)), left.pos):
            continue
        if any(n.head in (k, j) and _role(n) in ("amod", "nmod") for n in t):

            def signature(h):
                return sorted(_role(t[p]) for p in fan[h] if _role(t[p]) in ("amod", "nmod"))

            if signature(k) != signature(j):
                continue
        order = (*range(a), *range(i + 1, b), i, *range(a, i), *range(b, len(t)))
        yield order, a, b, k, j


def normalized(t, k, j, ids):
    """Compare two stars with the same external parent after renumbering."""
    if not (t[j].rel == "conj" and t[j].head == k):
        return
    rows = []
    for i, x in enumerate(t):
        if x.pos == "PUNCT":
            continue
        h = x.head
        rel = x.rel
        if i in (k, j):
            h = t[k].head
            rel = t[k].rel
        index = -1 if h < 0 else ids[h]
        if h in (k, j) and _role(x) in ("case", "cc"):
            index = min(ids[k], ids[j])
        rows.append((ids[i], x.lemma, x.pos, x.feats, rel, index))
    return sorted(rows)


def run(folder, inp, base, out):
    log = Counter()
    stats = []
    parser = _load("ru", (folder / "parser").resolve())
    with out.open("w") as stream:
        for d, text in dataset(inp):
            before = [Edit(**x) for x in json.loads((base / (d + ".json")).read_text())["bank"]]
            known = {_span_key(text, x) for x in before}
            blocked = _protected_blocks(text)
            tic = perf_counter()
            count = 0
            selected = []
            for off, s in sentences(text):
                tail = text[off + len(s) : off + len(s) + 480]
                if _SKIP.search(s) or not _RUS.search(s) or len(s) > 1000 or _COORD_RISK.search(s):
                    continue
                if _LATER_ORDINAL.match(tail) or _LINKED_ORDER.search(tail):
                    continue
                spans = tuple(_TOKEN.finditer(s))
                seq = tuple(m[0] for m in spans)
                if not 4 <= len(seq) <= 100 or (f := _frozen(seq)) is None:
                    continue
                t = parser.parse(seq)
                if not t:
                    continue
                for order, a, b, k, j in pair(t, *_topology(t)):
                    if f.intersection(range(a, b)):
                        continue
                    target = _spell(t, spans, order)
                    e = local_edit(s, target, off, "expand-pair-" + t[k].pos, 1.8)
                    if not e or any(blocked[e.start : e.end]) or _span_key(text, e) in known:
                        continue
                    count += 1
                    u = parser.parse(tuple(_TOKEN.findall(target)))
                    if len(u) != len(t) or normalized(t, k, j, tuple(range(len(t)))) != normalized(
                        u, order.index(j), order.index(k), order
                    ):
                        continue
                    selected.append(e)
            add = safe_bank(text, prepare(text, selected, compose=False))
            delta = bound(text, before + list(add)) - bound(text, before)
            for x in add:
                log[x.kind] += 1
                row = dict(
                    doc=d,
                    a=x.kind,
                    old=text[x.start : x.end],
                    new=x.text,
                    window=text[max(0, x.start - 35) : x.start]
                    + "["
                    + text[x.start : x.end]
                    + " → "
                    + x.text
                    + "]"
                    + text[x.end : x.end + 35],
                )
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stats.append(delta)
            print(d, count, len(add), round(delta, 2), round(perf_counter() - tic, 2), flush=True)
            stream.flush()
    print("summary", median(stats), log)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
