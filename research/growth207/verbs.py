"""Reversible determiner-clause edits with the same predicate and government."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from wassermark.meaning_constructions import _feat
from wassermark.meaning_linearize import _topology
from wassermark.meaning_syntax import _agreement, _inflect, _load, _morphology
from wassermark.meaning_text import Edit

from .pilot import sources


@dataclass(frozen=True)
class Variant:
    start: int
    end: int
    head: int
    tokens: tuple[str, ...]
    kind: str


def _norm(s):
    return s.casefold().replace("ё", "е")


def _gender(n):
    if _feat(n, "Number") == "Plur":
        return "Plur"
    return _feat(n, "Gender")


def _rivals(t, h):
    n = t[h]
    if n.rel in ("conj", "appos", "flat", "flat:name"):
        return True
    for k in range(h - 1, max(-1, h - 6), -1):
        z = t[k]
        if z.pos in ("PUNCT", "CCONJ", "VERB", "AUX", "ADP"):
            break
        if z.pos in ("NOUN", "PROPN", "PRON") and _gender(z) == _gender(n):
            return True
        if z.pos == "NUM":
            return True
    return False


def _time(t, h, x):
    # A present participle may denote simultaneity relative to a past event.
    if "Tense=Pres" not in x.feats:
        return True
    parent = t[h].head
    if parent < 0:
        return False
    return "Tense=Pres" in t[parent].feats and "VerbForm=Fin" in t[parent].feats


def _active_subject(t, i, h):
    x = t[i]
    if "Tense=Past" in x.feats and _gender(x) != _gender(t[h]):
        return False
    if any(n.head == i and n.rel == "obj" for n in t):
        return True
    # Plural nom./acc. for inanimates is a frequent object-relative trap.
    ambiguous = _gender(t[h]) == "Plur" and "Animacy=Anim" not in t[h].feats
    if not ambiguous:
        return True
    forms = [
        p.tag for p in _morphology().parse(x.word) if p.is_known and p.tag.POS == "VERB"
    ]
    return bool(forms) and all(f.transitivity == "intr" for f in forms)


def forms(t):
    fan, spans = _topology(t)
    for i, x in enumerate(t):
        h = x.head
        if (
            x.pos != "VERB"
            or x.rel not in ("acl", "acl:relcl")
            or h < 0
            or h + 2 > i
            or t[h + 1].word != ","
            or t[h].pos not in ("NOUN", "PROPN")
            or x.lemma in ("быть", "мочь", "смочь", "стать")
            or not spans[i]
            or _rivals(t, h)
            or not _time(t, h, x)
            or any(t[k].rel in ("conj", "nummod", "nummod:gov") for k in fan[h])
        ):
            continue
        if any(
            t[k].rel in ("conj", "cc", "mark", "parataxis", "advcl", "ccomp", "xcomp")
            or t[k].pos == "PART" for k in fan[i]
        ):
            continue
        a, b = spans[i]
        a += int(t[a].word == ",")
        if a != h + 2 or b <= i + 1 or t[i + 1].pos in ("PUNCT", "CCONJ"):
            continue
        if any(z.lemma == "который" and k != a for k, z in enumerate(t)):
            continue
        match = _agreement(t[h])
        if not match:
            continue
        number, case = match
        plural = number & {"sing", "plur"}
        rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | number)
        if not rel:
            continue
        tense = _feat(x, "Tense")
        if tense not in ("Past", "Pres"):
            continue
        passive = _feat(x, "Voice") == "Pass"
        if passive and (tense != "Past" or "Aspect=Perf" not in x.feats):
            continue
        part = ({"PRTF", tense.lower(), "pssv" if passive else "actv"} | number | case)
        pred = (
            {"PRTS", "pssv", "past", "perf"} | number if passive
            else {"VERB", "past", "indc"} | number if tense == "Past"
            else {"VERB", "pres", "indc", "3per"} | plural
        )
        pre = ("был",)
        if passive:
            aux = _inflect("был", {"VERB", "past"}, {"VERB", "past"} | number)
            if not aux:
                continue
            pre = (aux,)
        else:
            pre = ()
        if x.rel == "acl":
            if (
                "VerbForm=Part" not in x.feats or "Variant=Short" in x.feats
                or any(t[k].rel.startswith("nsubj") for k in fan[i])
            ):
                continue
            source, target = part, pred
            left = a
            kind = "finite"
        else:
            if (
                _norm(t[a].word) != _norm(rel)
                or t[a].head != i
                or not t[a].rel.startswith("nsubj")
                or _feat(t[a], "Case") != "Nom"
                or not _active_subject(t, i, h)
            ):
                continue
            if passive and (i < a + 2 or t[i - 1].word != pre[0]):
                continue
            source, target = pred, part
            left = a + 1
            kind = "participle"
        lead = t[left : i - (len(pre) if kind == "participle" else 0)]
        if len(lead) > 1 or any(
            z.head != i or z.pos != "ADV" or z.rel != "advmod" or
            z.word.lower() in ("ещё", "еще", "уже", "также", "только", "всегда")
            for z in lead
        ):
            continue
        value = _inflect(x.word, source, target)
        if not value:
            continue
        adjunct = tuple(z.word for z in lead)
        tokens = (rel, *adjunct, *pre, value) if kind == "finite" else (*adjunct, value)
        yield Variant(a, i + 1, i, tokens, kind)


def same_links(t, u, v, other):
    if len(u) != len(t) + len(v.tokens) - (v.end - v.start):
        return False
    for tree, slot in ((t, v), (u, other)):
        if tree[slot.head].head != slot.start - 2:
            return False
    if _norm(t[v.head].lemma) != _norm(u[other.head].lemma):
        return False

    def fold(tree, slot):
        def pos(k):
            if k < slot.start:
                return k
            if k < slot.end:
                return slot.start
            return k + slot.start + 1 - slot.end
        return tuple(
            (n.word, n.lemma, n.pos, n.rel, n.feats, pos(n.head))
            for k, n in enumerate(tree)
            if not slot.start <= k < slot.end
        )

    return fold(t, v) == fold(u, other)


def paired(t, v, parser):
    source = tuple(z.word for z in t)
    replacement = source[: v.start] + v.tokens + source[v.end :]
    u = parser.parse(replacement)
    if not u:
        return False
    for inverse in forms(u):
        if inverse.start != v.start or inverse.end != v.start + len(v.tokens):
            continue
        if tuple(map(_norm, inverse.tokens)) != tuple(map(_norm, source[v.start : v.end])):
            continue
        if same_links(t, u, v, inverse):
            return True
    return False


def edits(text, folder, model, minimum=0):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    for off, s, matches, t in sources(text, folder, parser):
        for v in forms(t):
            counts = model.get(_norm(t[v.head].lemma), (0, 0))
            if min(counts) < minimum or not paired(t, v, parser):
                continue
            a = off + matches[v.start].start()
            b = off + matches[v.end - 1].end()
            yield Edit(a, b, " ".join(v.tokens), 1.25, "growth-" + v.kind)
