"""Probe date licensing of optional auxiliaries and symmetric subject rotations."""

from __future__ import annotations

from collections import Counter
import re

from wassermark.meaning_constructions import _feat, _frozen
from wassermark.meaning_editor import local_edit
from wassermark.meaning_flex import _agrees
from wassermark.meaning_linearize import _complex, _topology, _windows
from wassermark.meaning_syntax import _spell
from wassermark.meaning_text import words

from . import grammar, order


def historical(t, w, slot, timing):
    """Return a local construction whose action can be anchored to the past."""
    if slot.group not in ("add-aux", "drop-aux"):
        return
    v = slot.end - 1
    if t[v].rel != "root" or t[v].lemma in ("вынудить", "предназначить", "связать"):
        return
    counts = timing.get(t[v].lemma.replace("ё", "е"))
    if not counts or min(counts[2:]) < 3:
        return
    dependents = [i for i, z in enumerate(t) if z.head == v]
    if any(
        t[i].rel in ("xcomp", "advcl", "ccomp", "conj", "cc", "mark")
        or t[i].pos == "PART" or t[i].word.lower() in grammar._FOCUS
        for i in dependents
    ):
        return
    if any("Tense=Pres" in x.feats and grammar.finite(x) for x in t):
        return
    subjects = [i for i in dependents if t[i].rel.startswith("nsubj")]
    if len(subjects) > 1:
        return
    if any(w[k] in ("с", "до", "после") and w[k + 1].isdecimal()
           for k in range(len(t) - 1)):
        return
    for i in dependents:
        head = t[i]
        if head.rel.startswith("obl") and _feat(head, "Case") == "Ins":
            if slot.group == "add-aux" or "Animacy=Anim" not in head.feats:
                continue
            if any(z.head == i and z.rel == "case" for z in t):
                continue
            if head.pos in ("NOUN", "PROPN") and subjects:
                return "agent"
    for i in range(1, len(t) - 1):
        if not w[i].isdecimal() or abs(v - i) > 14:
            continue
        if any(z.pos in ("PUNCT", "CCONJ", "PART", "VERB") for z in t[min(i, v) + 1 : max(i, v)]):
            continue
        if not any(t[j].rel == "obl" and j in dependents
                   for j in range(max(0, i - 3), min(i + 3, len(t)))):
            continue
        if len(w[i]) == 4 and 1000 <= int(w[i]) <= 2023:
            if w[i + 1] in ("году", "года") and (
                w[i - 1] in ("в", "начале", "конце", "середине")
                or t[i - 1].lemma in grammar._MONTH
            ):
                return "year"
        elif (
            slot.group == "drop-aux" and 1 <= int(w[i]) <= 31
            and t[i + 1].lemma in grammar._MONTH and w[i - 1] not in ("до", "после", "с")
        ):
            return "day"


def rotations(t, ms, off, orders):
    locked = _frozen(tuple(n.word for n in t))
    if locked is None:
        return
    fan, spans = _topology(t)
    for h, row in _windows(t, fan, spans):
        if t[h].rel != "root" or t[h].pos != "VERB":
            continue
        if "VerbForm=Fin" not in t[h].feats and "Variant=Short" not in t[h].feats:
            continue
        if any(t[k].rel in ("conj", "advcl", "xcomp", "obj", "iobj")
               or t[k].pos == "PART" or t[k].word.casefold() in order._LIMIT
               for k in fan[h]):
            continue
        row = _complex(t, row)
        pivot = order.order_class(row)
        if pivot is None or pivot == 0 or pivot + 1 >= len(row):
            continue
        x, v, y = row[pivot - 1 : pivot + 2]
        if {x.role, y.role} != {"nsubj", "obl"}:
            continue
        sub, phrase = (x, y) if x.role == "nsubj" else (y, x)
        op = order.label(t, phrase)
        if not op or t[sub.root].pos not in ("NOUN", "PROPN"):
            continue
        if x.start or not _agrees(t, fan, h, sub.root):
            continue
        if t[phrase.root].pos == "PRON" or not order._possible(
            t, h, row, phrase, pivot - 1, pivot + 1, locked,
        ):
            continue
        key = t[h].lemma.replace("ё", "е") + "|" + op
        full = key + "/" + _feat(t[phrase.root], "Case")
        if full not in orders or min(orders[full][0], orders[full][2]) < 3:
            continue
        new = [y, v, x]
        indices = (
            *(k for u in new for k in range(u.start, u.stop)), *range(y.stop, len(t)),
        )
        s = ms[0].string
        revised = _spell(t, ms, indices)
        if Counter(words(s)) != Counter(words(revised)):
            continue
        kind = "SVP-PVS" if x == sub else "PVS-SVP"
        e = local_edit(s, revised, off, "growth-rotation-" + kind, 1.5)
        if e and not re.search(r"[^\S ]|  ", s[:ms[y.stop - 1].end()]):
            yield order.Move(
                e, indices, kind, op, h, phrase.start, phrase.stop,
                (orders[key][0], orders[key][2]),
                (orders[full][0], orders[full][2]),
            )
