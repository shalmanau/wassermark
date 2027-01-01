"""Experimental, author-side grammatical variants for Russian prose (S194-D).

All operations are independent of the payload. A matching dependency tree
after rewriting is necessary for the shifts but not sufficient for equivalence.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from wassermark.meaning_constructions import _frozen
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_flex import _RUS, _SKIP, _SCOPE, _calendar
from wassermark.meaning_linearize import _complex, _feat, _rel, _topology, _windows
from wassermark.meaning_syntax import _TOKEN, _load, _aligned, _spell
from wassermark.meaning_text import Edit, words


_DEP = {"nsubj": "S", "H": "V", "obl": "P", "obj": "O", "iobj": "D", "advmod": "A"}
_LIMIT = frozenset(
    {
        "между",
        "как",
        "не",
        "также",
        "больше",
        "потом",
        "затем",
        "там",
        "здесь",
        "уже",
        "только",
        "еще",
        "ещё",
    }
)
_SLOT = frozenset({"в", "во", "на", "при", "под"})
_CUTOFF = frozenset({".", ";", "!", ",", "…"})


def _nominal(t, u):
    return (
        t[u.root].pos in ("NOUN", "PROPN", "PRON")
        and u.size <= 6
        and all(
            x.pos in ("NOUN", "PROPN", "PRON", "ADJ", "DET", "NUM")
            and (x.rel.partition(":")[0] not in ("appos", "conj", "acl"))
            for x in t[u.start : u.stop]
        )
    )


def _subject(t, h, u):
    if not _nominal(t, u):
        return False
    x = t[u.root]
    return _feat(x, "Case") == "Nom" and all(
        not _feat(x, f) or not _feat(t[h], f) or _feat(x, f) == _feat(t[h], f)
        for f in ("Number", "Gender")
    )


def _frame(t, u):
    """Identify a complete frame independently of the position of its head."""
    if u.role != "obl" or u.size > 8 or u.size < 2:
        return
    g = t[u.start : u.stop]
    if (cal := _calendar(t, u.start)) and cal[0] == u.stop:
        return "time"
    if not (
        g[0].pos == "ADP"
        and g[0].head == u.root
        and t[u.root].pos in ("NOUN", "PROPN")
        and all(n.pos in ("NOUN", "PROPN", "ADJ", "NUM", "DET") for n in g[1:])
        and all(_rel(n) not in ("acl", "flat", "appos", "conj") for n in g)
    ):
        return
    if g[0].word.lower() in _SLOT and _feat(t[u.root], "Case") == "Loc":
        return "place"
    if g[0].word.lower() in ("после", "перед", "во", "при", "за", "через", "до", "к"):
        if t[u.root].lemma in (
            "месяц",
            "сезон",
            "год",
            "время",
            "момент",
            "час",
            "день",
            "неделя",
            "вечер",
            "утро",
        ):
            return "time"
    if g[0].word.lower() in ("для", "после", "перед") and t[u.root].word.islower():
        return "event"


def _legal(t, h, segment, a, b):
    """Reject clausal, agent and information-scope crossings."""
    if b - a > 16 or any(
        _SCOPE.fullmatch(n.word) or n.word.lower() in _LIMIT or n.pos in ("SCONJ", "PART")
        for n in t[max(a - 1, 0) : b + 1]
    ):
        return False
    if any(n.pos in {"PUNCT", "CCONJ", "SYM"} for n in t[a:b]):
        return False
    if a and (
        t[a - 1].pos in {"ADP", "DET", "ADJ", "NUM", "AUX", "PART"}
        or t[a - 1].word in {"—", "–", "-", "/"}
    ):
        return False
    if b < len(t) and t[b].word in {"—", "–", "-", "/", "(", ":", "«"}:
        return False
    if any(
        u.role == "nsubj" and not _subject(t, h, u) or u.role == "obj" and not _nominal(t, u)
        for u in segment
    ):
        return False
    if any(n.rel in ("fixed", "flat:foreign", "appos", "parataxis", "conj") for n in t[a:b] if n != t[h]):
        return False
    if any(n.head == h and n.rel in ("conj", "advcl") and "VerbForm=Conv" not in n.feats for n in t):
        return False
    return True


def _rotations(t, h, row):
    """Rotate a time/place/purpose frame in an otherwise fixed chain S-V-O."""
    for i, frame in enumerate(row):
        kind = _frame(t, frame)
        if not kind:
            continue
        for direction in (1, -1):
            for size in (1, 2, 3, 4):
                first = min(i, i + size * direction)
                last = max(i, i + size * direction)
                if first < 0 or last >= len(row):
                    break
                segment = row[first : last + 1]
                before, after = segment[0].start, segment[-1].stop
                core = segment[1:] if direction == 1 else segment[:-1]
                roles = "".join(_DEP.get(u.role, "?") for u in core)
                head = any(u.root == h for u in core)
                start = before == 0 or t[before - 1].word in (",", ";")
                end = after == len(t) or t[after].word in _CUTOFF
                if not _legal(t, h, segment, before, after):
                    continue
                if roles == "S" and start and after <= h and kind == "time":
                    yield first, last, tuple(reversed(range(first, last + 1))), kind + "-topic", 1.3
                    continue
                if not head:
                    continue
                if roles in ("VS", "SV") and (roles == "VS") == (direction == 1):
                    subj = core[1] if direction == 1 else core[0]
                    if (
                        end
                        and t[subj.root].pos in ("NOUN", "PROPN")
                        and (start or t[before - 1].pos not in ("VERB", "NOUN", "PRON"))
                        and kind in ("time", "place")
                    ):
                        yield first, last, tuple(reversed(range(first, last + 1))), kind + "-invert", 1.45
                if roles not in ("SV", "SVO", "VO", "SVD", "VD", "V", "SVA", "SVP", "VP"):
                    continue
                if not end and not (kind == "time" and t[after].pos == "ADP"):
                    continue
                if roles.endswith("P") and (kind != "time" or not _frame(t, core[-1])):
                    continue
                if roles in ("SV", "V") and kind != "time":
                    continue
                if roles.startswith("S") and not start:
                    continue
                if not roles.startswith("S") and start:
                    continue
                if roles == "V" and direction < 0 and core[0].size == 1:
                    continue
                if roles[-1] == "D" and t[core[-1].root].pos != "PRON":
                    continue
                if roles[-1] == "A" and core[-1].size > 1:
                    continue
                if direction == 1:
                    keys = (*range(first + 1, last + 1), first)
                else:
                    keys = (last, *range(first, last))
                yield first, last, keys, kind + "-edge", 1.35


def _datives(t, h, row):
    for i, (l, r) in enumerate(zip(row, row[1:])):
        seg = (l, r)
        if l.role == "H" and r.role in ("obj", "iobj"):
            other = r
        elif r.role == "H" and l.role in ("obj", "iobj"):
            other = l
        else:
            continue
        a, b = l.start, r.stop
        if not _legal(t, h, seg, a, b) or not a:
            continue
        if t[a - 1].pos not in ("NOUN", "PROPN", "PRON", "ADV", "CCONJ"):
            continue
        if t[h].rel == "conj" or "VerbForm=Fin" not in t[h].feats:
            continue
        node = t[other.root]
        if node.pos != "PRON" or other.size != 1 or "Person=3" not in node.feats:
            continue
        if other.role == "obj" and "Case=Acc" not in node.feats:
            continue
        if other.role == "iobj" and "Case=Dat" not in node.feats:
            continue
        if b < len(t) and t[b].pos in ("VERB", "AUX", "ADJ", "PROPN"):
            continue
        yield i, i + 1, (i + 1, i), "clitic", 1.35


def _orders(t, fan, spans, locked):
    seen = set()
    for h, row in _windows(t, fan, spans):
        if t[h].pos != "VERB" or t[h].rel not in ("root", "conj", "ccomp", "advcl", "acl:relcl"):
            continue
        if not ("VerbForm=Fin" in t[h].feats or "Variant=Short" in t[h].feats):
            continue
        row = _complex(t, row)
        if not any(u.root == h for u in row):
            continue
        for generate in (_rotations, _datives):
            for i, j, indices, kind, cost in generate(t, h, row):
                a, b = row[i].start, row[j].stop
                if locked.intersection(range(a, b)):
                    continue
                order = (
                    *range(a),
                    *(z for k in indices for z in range(row[k].start, row[k].stop)),
                    *range(b, len(t)),
                )
                if order not in seen:
                    seen.add(order)
                    yield order, kind, cost


def _edits(text, folder):
    from wassermark.meaning_native import _protected_blocks

    parser = _load("ru", (folder / "parser").resolve())
    blocked = _protected_blocks(text)
    for off, s in sentences(text):
        if _SKIP.search(s) or not _RUS.search(s) or len(s) > 1100:
            continue
        matches = tuple(_TOKEN.finditer(s))
        seq = tuple(m[0] for m in matches)
        if not 4 <= len(seq) <= 100 or seq[-1] in ("?", "!") or (locked := _frozen(seq)) is None:
            continue
        t = parser.parse(seq)
        if not t:
            continue
        fan, spans = _topology(t)
        for order, kind, cost in _orders(t, fan, spans, locked):
            target = _spell(t, matches, order)
            e = local_edit(s, target, off, "expand-" + kind, cost)
            if not e or any(blocked[e.start : e.end]) or re.search(r"[^\S ]|  ", text[e.start : e.end]):
                continue
            if Counter(words(s)) != Counter(words(target)):
                continue
            u = parser.parse(tuple(_TOKEN.findall(target)))
            if _aligned(t, u, order) and all(t[k].lemma == u[j].lemma for j, k in enumerate(order)):
                yield e


def edits(text: str, folder: Path) -> list[Edit]:
    folder = Path(folder)
    if (
        not text
        or not _RUS.search(text)
        or not (folder / "parser" / "russian-syntagrus.udpipe").is_file()
    ):
        return []
    return list(_edits(text, folder))
