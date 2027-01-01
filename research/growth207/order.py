"""Move one constituent in verb-specific attested order slots."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from wassermark.meaning_constructions import _feat, _frozen
from wassermark.meaning_editor import local_edit
from wassermark.meaning_linearize import _complex, _topology, _windows
from wassermark.meaning_syntax import _load, _same_tree, _spell, _TOKEN
from wassermark.meaning_text import Edit, words

from .grammar import _FOCUS
from .pilot import sources

_ROLE = {"nsubj": "S", "H": "V", "obl": "P", "obj": "O", "iobj": "D", "advmod": "A"}
_LIMIT = _FOCUS | {
    "что", "где", "когда", "как", "только", "почему", "зачем", "между", "соответственно",
    "поэтому", "несмотря", "куда", "откуда", "однако", "свой", "сам", "только",
}
_NOM = {"ADJ", "NOUN", "PROPN", "NUM", "DET", "PRON"}


@dataclass(frozen=True)
class Move:
    edit: Edit
    order: tuple[int, ...]
    kind: str
    operator: str
    v: int
    start: int
    stop: int
    coarse: tuple[int, int]
    fine: tuple[int, int]


def order_class(row):
    pivot = next((i for i, u in enumerate(row) if u.role == "H"), None)
    if pivot is None:
        return None
    return pivot


def label(t, p):
    first = t[p.start]
    if p.role == "advmod" and p.size == 1 and first.pos == "ADV":
        return "a/" + first.word.lower().replace("ё", "е")
    if p.role != "obl" or not 2 <= p.size <= 6 or first.pos != "ADP":
        return None
    if first.head != p.root or first.rel != "case":
        return None
    if t[p.root].pos not in ("NOUN", "PROPN", "PRON"):
        return None
    if not all(n.pos in _NOM for n in t[p.start + 1 : p.stop]):
        return None
    prep = first.word.lower()
    return "p/" + {"во": "в", "со": "с", "об": "о"}.get(prep, prep)


def _state(rows, movable):
    p, v = rows.index(movable), order_class(rows)
    return 2 * int(p > v) + int(abs(v - p) > 1)


def _possible(t, h, row, active, left, right, blocked):
    a, b = row[left].start, row[right].stop
    if b - a > 14 or blocked.intersection(range(a, b)):
        return False
    if a and (t[a - 1].pos in ("ADP", "DET", "ADJ", "NUM", "PART", "AUX") or
              t[a - 1].word in ("—", "–", "-", "/")):
        return False
    if b < len(t) and t[b].word in ("—", "–", "-", "/", "(", ":", "«", "»"):
        return False
    if any(n.word.casefold() in _LIMIT or n.lemma in ("который", "чей", "что", "кто")
           for n in t[max(a - 1, 0) : b + 1]):
        return False
    for u in row[left : right + 1]:
        if u.role not in _ROLE:
            return False
        for z in t[u.start : u.stop]:
            if z.pos in ("PUNCT", "SCONJ", "CCONJ", "PART", "SYM", "X"):
                return False
            if z != t[h] and z.rel in ("acl", "fixed", "appos", "conj", "acl:relcl"):
                return False
        if u.role in ("nsubj", "obj", "iobj"):
            if not all(n.pos in _NOM for n in t[u.start : u.stop]):
                return False
            if u.role == "nsubj" and _feat(t[u.root], "Case") != "Nom":
                return False
        if u.role == "advmod" and not label(t, u):
            return False
    return True


def proposals(t, ms, offset, orders):
    locked = _frozen(tuple(n.word for n in t))
    if locked is None:
        return
    fan, spans = _topology(t)
    for h, row in _windows(t, fan, spans):
        if t[h].pos not in ("VERB", "AUX"):
            continue
        if "VerbForm=Fin" not in t[h].feats and "Variant=Short" not in t[h].feats:
            continue
        if any(t[k].pos == "PART" or t[k].word.casefold() in _LIMIT for k in fan[h]):
            continue
        row = _complex(t, row)
        pivot = order_class(row)
        if pivot is None:
            continue
        for p, active in enumerate(row):
            op = label(t, active)
            if not op:
                continue
            key = t[h].lemma.replace("ё", "е") + "|" + op
            if key not in orders:
                continue
            full = key + "/" + _feat(t[active.root], "Case")
            coarse = orders[key]
            fine = orders.get(full, (0, 0, 0, 0)) if op.startswith("p/") else coarse
            before = _state(row, active)
            for place in range(max(0, p - 3), min(p + 4, len(row))):
                if place == p:
                    continue
                left, right = sorted((p, place))
                if not _possible(t, h, row, active, left, right, locked):
                    continue
                new = list(row)
                new.insert(place, new.pop(p))
                after = _state(new, active)
                if before == after or not min(coarse[before], coarse[after]):
                    continue
                a, b = row[left].start, row[right].stop
                span = new[left : right + 1]
                order = (
                    *range(a),
                    *(k for u in span for k in range(u.start, u.stop)),
                    *range(b, len(t)),
                )
                kind = "".join(_ROLE[u.role] for u in row[left : right + 1])
                kind += "-" + "".join(_ROLE[u.role] for u in span)
                s = ms[0].string
                revised = _spell(t, ms, order)
                if Counter(words(s)) != Counter(words(revised)):
                    continue
                edit = local_edit(s, revised, offset, "growth-order-" + kind, 1.5)
                if edit and not re.search(r"[^\S ]|  ", s[ms[a].start() : ms[b - 1].end()]):
                    yield Move(
                        edit, order, kind, op, h, active.start, active.stop,
                        (coarse[before], coarse[after]), (fine[before], fine[after]),
                    )


def matches(t, ms, off, move, parser):
    s = ms[0].string
    e = move.edit
    revised = s[: e.start - off] + e.text + s[e.end - off :]
    check = parser.parse(tuple(_TOKEN.findall(revised)))
    return _same_tree(t, check, move.order)


def edits(text, folder, orders, minimum=1):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    for off, s, matches_, t in sources(text, folder, parser):
        for move in proposals(t, matches_, off, orders):
            if min(move.coarse) >= minimum and matches(t, matches_, off, move, parser):
                yield move.edit
