"""Constrain corpus-derived slots by syntax and temporal/semantic scope."""

from __future__ import annotations

import re
from pathlib import Path

from wassermark.meaning_constructions import _feat
from wassermark.meaning_syntax import _load, _morphology, _same_tree

from .pilot import candidates, emit, sources


_FOCUS = frozenset(
    "не нет ни даже всего лишь только тоже также оба обе уже ещё еще же именно как именно ли ведь если только будто лишь якобы хотя".split()
)
_MONTH = frozenset(
    "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()
)
_PERIOD = frozenset(
    "год месяц неделя день час минута секунда десятилетие полгода век мгновение сутки год век".split()
)
_ORDINAL = re.compile(r"[1-9][0-9]*(?:-[а-я]+)?")
_BOUNDARY = frozenset((",", ";", ":"))


def finite(node):
    return node.pos in ("AUX", "VERB") and "VerbForm=Fin" in node.feats


def safe_mobile(t, w, r):
    i, j = r.start, r.end
    if not i or j >= len(t) or r.group == "mobile-adv":
        return False
    if t[i - 1].pos in ("PART", "ADP", "ADV", "VERB", "AUX") or w[i - 1] in _FOCUS:
        return False
    v = i if t[i].pos in ("VERB", "AUX") else j - 1
    k = j - 1 if v == i else v - 1
    if t[v].pos != "VERB" or not finite(t[v]) or w.count(w[k]) > 1:
        return False
    if any(n.head == v and n.pos == "PART" for n in t):
        return False
    if any(n.head == k and n.rel != "case" for n in t):
        return False
    if t[i - 1].head != v or t[i - 1].rel != "nsubj" or t[i - 1].pos not in ("PROPN", "PRON", "NOUN"):
        return False
    if r.group == "mobile-acc" and (
        t[j].pos not in ("ADP", "PUNCT", "ADV") or t[k].rel != "obj"
    ):
        return False
    if w[j] in _FOCUS or t[j].pos == "VERB":
        return False
    return True


def dated(t, w, r):
    v = r.end - 1
    if t[v].rel not in ("root", "conj") or t[v].lemma in ("вынудить", "мочь", "должен"):
        return False
    if any(
        z.head == v and (z.rel in ("xcomp", "advcl", "ccomp") or z.pos == "PART")
        for z in t
    ):
        return False
    for i, n in enumerate(t):
        if not (w[i].isdecimal() and len(w[i]) == 4 and 1000 <= int(w[i]) <= 2023):
            continue
        if not i or w[i + 1 : i + 2] not in {("года",), ("году",), ("годах",)}:
            continue
        if (
            w[i - 1] not in {"в", "начале", "конце", "середине", "—", "–"}
            and t[i - 1].lemma not in _MONTH
        ):
            continue
        if abs(i - v) > 14 or any(
            x.pos in ("VERB", "CCONJ", "PUNCT", "PART")
            for x in t[min(i, v) + 1 : max(i, v)]
        ):
            continue
        if any(z.head == v and z.rel == "obl" for z in t[max(i - 3, 0) : i + 2]):
            return True
    return False


def safe_relative(t, w, r):
    i, j = r.start, r.end
    if i < 2 or w[i - 1] != "," or t[i - 2].pos != "NOUN" or w.count("где") > 1:
        return False
    noun = t[i - 2]
    h = t[j - 1].head
    if h < j or t[h].head != i - 2 or t[h].rel != "acl:relcl":
        return False
    comp = [w[k] for k, z in enumerate(t) if z.head == i - 2 and z.rel == "case"]
    if len(comp) != 1 or comp[0] not in ("в", "на"):
        return False
    if _feat(noun, "Number") == "Plur":
        rel = "которых"
    else:
        rel = {"Fem": "которой", "Masc": "котором", "Neut": "котором"}.get(_feat(noun, "Gender"))
        if not rel:
            return False
    expected = comp[0] + " " + rel
    return w[i] == "где" and r.output == expected


def filter_slot(t, w, r, model):
    i, j = r.start, r.end
    a = " ".join(w[i:j])
    b = r.output
    g = r.group
    u = t[i]
    prev = w[i - 1] if i else None
    if j >= len(t):
        return False
    nxt = t[j]
    if g.startswith("mobile-"):
        return safe_mobile(t, w, r)
    if g in ("drop-aux", "add-aux"):
        return dated(t, w, r)
    if g == "relative":
        return safe_relative(t, w, r)
    if g == "contrast":
        return (
            {a, b} == {"но", "однако"}
            and (not i or prev in {",", ";"})
            and w[j] not in _FOCUS
            and w[j] not in {"и", "а", "но", "что", "зато", "когда"}
            and nxt.pos != "PUNCT"
            and not set(w[:i]) & {"хотя", "только", "вопреки"}
            and any(finite(x) for x in t[j:])
            and (not i or any(finite(x) for x in t[:i]))
        )
    if g == "sequence":
        return (
            a in ("затем", "потом", "после этого")
            and b in ("затем", "после этого", "потом")
            and (not i or prev in (",", ";", "а", "и"))
            and nxt.pos in ("VERB", "AUX", "PRON", "PROPN", "NOUN")
            and not set(w[max(i - 2, 0) : i]) & _FOCUS
            and (a != "после этого" or nxt.pos not in ("NOUN", "PROPN"))
            and w[j] not in {"как", "то", "чтобы", "же", "уже", "что"}
        )
    if g == "sequence_clause":
        return (
            prev == ","
            and (a == "после чего" and b in ("а затем", "затем")
                 or b == "после чего" and a in ("затем", "а затем"))
            and any(finite(x) for x in t[:i])
            and any(finite(x) for x in t[j : j + 4])
            and nxt.pos != "PUNCT"
        )
    if g == "during":
        if b not in ("в ходе", "во время", "в период") or a == "в годы":
            return False
        head = next(
            (k for k in range(j, min(j + 4, len(t))) if t[k].pos == "NOUN"),
            None,
        )
        if head is None or _feat(t[head], "Case") != "Gen":
            return False
        if any(z.pos not in ("ADJ", "DET") for z in t[j:head]):
            return False
        return all(model["slots"][v][1].get(w[head], 0) >= 3 for v in (a, b))
    if g == "later":
        if {a, b} == {"позже", "позднее"}:
            return True
        return (
            (not i or prev in ("а", "но", ",", ";", "и"))
            and nxt.pos in ("PROPN", "PRON", "AUX", "VERB", "NOUN", "ADP")
            and any("Tense=Past" in z.feats and finite(z) for z in t[j : j + 8])
            and w[j] not in {"чем", "этого", "того", "же", "на", "после"}
            and not set(w[max(0, i - 3) : i]) & _FOCUS
        )
    if g == "including":
        return {a, b} == {"например", "к примеру"} and w[j] == ","
    if g == "again":
        return "опять" not in (a, b) and not set(w[max(0, i - 3) : i]) & _FOCUS
    if g in ("limit", "number", "bound"):
        if prev in _FOCUS or w[j] in _FOCUS:
            return False
        if g == "limit":
            return {a, b} == {"лишь", "только"} and nxt.pos in ("ADP", "NUM")
        if not w[j].isdecimal() or j + 1 >= len(t) or t[j + 1].pos != "NOUN":
            return False
        if w[j].endswith(("1", "2", "3", "4")) or prev in ("в", "к", "со", "по", "после"):
            return False
        return min(r.right) > 4 and _feat(t[j + 1], "Case") == "Gen"
    if g.startswith("copula"):
        return (
            a.startswith("явля")
            and nxt.pos in ("NOUN", "ADJ")
            and _feat(nxt, "Case") == "Ins"
        )
    if g == "among":
        return (
            a == "среди"
            and any(z.lemma == "быть" and finite(z) for z in t[j : j + 6])
            and min(r.right) >= 2
        )
    if g == "elapsed":
        if not i or prev in _BOUNDARY or prev == "а":
            k = j + (1 if nxt.pos in ("NUM", "DET") else 0)
            return (
                k < len(t) - 1
                and t[k].lemma in _PERIOD
                and w[k] not in ("день", "сутки")
                and t[k + 1].pos not in ("ADJ", "NOUN", "NUM")
                and any(finite(z) for z in t[k + 1 :])
            )
        return False
    if g == "located":
        return (
            a.startswith("располож")
            and b == "находится"
            and w[j] in ("в", "на")
            and not set(w[max(i - 3, 0) : i]) & {"была", "был", "было", "будет", "не"}
        )
    if g == "range":
        return not i and w[i + 4 : i + 5] == ("год",)
    if g.startswith("take"):
        return w[j] == "в" and (not i or prev not in _FOCUS)
    if g == "adverb":
        return (not i or prev not in _FOCUS) and b == "в первый раз" and finite(nxt)
    return False


def edits(text, folder, model):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    for offset, s, matches, t in sources(text, folder, parser):
        w = tuple(z.word.lower() for z in t)
        for slot in candidates(t, model):
            if not filter_slot(t, w, slot, model):
                continue
            if slot.group.startswith("mobile-"):
                i, j = slot.start, slot.end
                sub = list(range(i, j))
                if t[i].pos == "VERB":
                    sub = sub[1:] + sub[:1]
                else:
                    sub = sub[-1:] + sub[:-1]
                order = tuple(range(i)) + tuple(sub) + tuple(range(j, len(t)))
                new = parser.parse(tuple(t[k].word for k in order))
                if not _same_tree(t, new, order):
                    continue
            yield emit(text, offset, matches, slot)
