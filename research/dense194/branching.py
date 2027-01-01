"""Experimental writer-side Russian structural alternatives (S194-D).

Move only between renderings of one syntactic unit, without modifying a fact
or choosing any of the user's bits here. Neither equivalence nor naturalness
is guaranteed by a dependency parse. See research/dense194 for failure cases.
"""

from __future__ import annotations

from pathlib import Path
import re
from wassermark.meaning_constructions import _frozen, _children, _role, _Rule, _feat
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_flex import _RUS, _SKIP, _SCOPE
from wassermark.meaning_forms import (
    _repeat,
    _other_antecedent,
    _ambiguous_agent,
    _adjectival,
    _present_context,
)
from wassermark.meaning_linearize import _topology
from wassermark.meaning_syntax import _TOKEN, _load, _agreement, _inflect
from wassermark.meaning_text import Edit


_HEAVY = {"acl", "advcl", "ccomp", "xcomp", "parataxis", "fixed", "flat", "appos", "nummod"}
_STOP = {
    "ни",
    "не",
    "только",
    "лишь",
    "вместе",
    "как",
    "также",
    "так",
    "между",
    "включая",
    "соответственно",
    "сравнению",
    "сразу",
    "обе",
    "оба",
    "всех",
    "своих",
    "свои",
    "друг",
    "обоих",
    "обеих",
    "поочерёдно",
}
_NOMINAL = {"NOUN", "ADJ", "PROPN", "ADP"}


def _text(t, a, b):
    return " ".join(n.word for n in t[a:b])


def _capital(value):
    return value[0].upper() + value[1:]


def _lower(t, i, value):
    if i or t[i].pos == "PROPN" or t[i].named or value.split()[0].isupper():
        return value
    return value[0].lower() + value[1:]


def _constituents(t, fan, spans):
    """Two complete, adjacent, non-scope-bearing noun phrases."""
    for i, c in enumerate(t):
        if c.rel != "cc" or not i or c.word != "и" or c.head <= i:
            continue
        j = c.head
        right = t[j]
        k = right.head
        if not (0 <= k < i and right.rel == "conj" and spans[k] and spans[j]):
            continue
        left = t[k]
        if (
            left.pos not in ("NOUN", "PROPN", "ADJ")
            or right.pos != left.pos
            or not _feat(left, "Case")
            or _feat(left, "Case") != _feat(right, "Case")
            or _role(left) not in ("obj", "iobj", "nsubj", "nmod", "obl", "amod")
            or left.head < 0
            or len(_children(t, k, "conj")) != 1
            or _children(t, j, "conj")
            or any(t[p].pos in ("PART", "CCONJ") for p in fan[k])
        ):
            continue
        a, b = spans[k]
        d, e = spans[j]
        while a < k and t[a].word in (",", ";"):
            a += 1
        while b > j + 1 and t[b - 1].word in (",", ";", "."):
            b -= 1
        while e > j + 1 and t[e - 1].word in (",", ";", "."):
            e -= 1
        if d != i or b != e or b - a > 15 or min(i - a, b - i - 1) < 1:
            continue
        if any(n.word.lower() in _STOP or _SCOPE.fullmatch(n.word) for n in t[max(a - 5, 0) : b + 1]):
            continue
        if any((n.pos not in _NOMINAL or _role(n) in _HEAVY) for n in t[a:i] + t[i + 1 : b]):
            continue
        if a and (
            t[a - 1].pos in ("DET", "ADJ", "NUM", "ADP", "PROPN", "PART")
            or t[a - 1].word in ("—", "–", "-", "/")
        ):
            continue
        if (
            b < len(t)
            and t[b].pos in ("NOUN", "PROPN", "ADJ", "NUM", "DET", "PART")
            and left.pos != "ADJ"
        ):
            continue
        if any(n.rel == "amod" and _feat(n, "Number") != _feat(t[n.head], "Number") for n in t[a:b]):
            continue
        if left.pos == "ADJ" and not (
            i - k == 1
            and j == i + 1
            and _feat(left, "Number") == _feat(right, "Number")
            and _feat(left, "Gender") == _feat(right, "Gender")
            and t[left.head].pos == "NOUN"
            and left.head == b
        ):
            continue
        if left.pos == "PROPN" and not (
            left.rel == "obl" and _feat(left, "Animacy") == "Inan" and i == k + 1 and b == j + 1
        ):
            continue
        left_mod = tuple(_role(t[v]) for v in fan[k] if _role(t[v]) in ("amod", "nmod"))
        right_mod = tuple(_role(t[v]) for v in fan[j] if _role(t[v]) in ("amod", "nmod"))
        if ("nmod" in left_mod) != ("nmod" in right_mod):
            continue
        if "amod" in left_mod and "amod" not in right_mod:
            continue
        if _role(left) == "nsubj" and _feat(t[left.head], "Number") != "Plur":
            continue
        if any(n.word.istitle() and n.pos != "PROPN" for n in t[a + 1 : b]):
            continue
        left_case = _children(t, k, "case")
        right_case = _children(t, j, "case")
        if left_case and left_case != [a] or right_case and right_case != [i + 1]:
            continue
        if right_case and not left_case:
            continue
        if left_case and right_case and t[a].lemma != t[i + 1].lemma:
            continue
        yield a, b, i, k, j, bool(left_case), bool(right_case)


def _parallel(t, fan, spans):
    for a, b, i, k, j, lp, rp in _constituents(t, fan, spans):
        left = _lower(t, a, _text(t, a, i))
        right = _text(t, i + 1, b)
        prep = _repeat(t[a].word.lower(), t[i + 1].word.lower()) if lp and not rp else None
        if lp and not rp and not prep:
            continue
        take = prep + " " + right if prep else right
        if prep:
            yield _Rule(a, b, left + " и " + take, "shared", 1.3)
        if b - a >= 4 or lp:
            yield _Rule(a, b, "как " + left + ", так и " + take, "both", 1.6)
            if t[k].pos != "ADJ":
                yield _Rule(a, b, left + ", а также " + right, "plus", 1.5)
            if prep and t[k].pos != "ADJ":
                yield _Rule(a, b, left + ", а также " + take, "plus-repeat", 1.65)


def _partforms(t, fan, spans):
    """Render a dependent finite verb or participle as a word-form tuple."""
    for h, v in enumerate(t):
        if v.rel not in ("acl", "acl:relcl") or v.pos != "VERB" or v.head < 0 or not spans[h]:
            continue
        noun = t[v.head]
        if noun.pos not in ("NOUN", "PROPN") or noun.rel == "conj" or "Abbr=Yes" in noun.feats:
            continue
        if any(
            _role(t[z]) in ("conj", "cc", "mark", "advcl", "parataxis", "ccomp") or t[z].pos == "PART"
            for z in fan[h]
        ):
            continue
        if any(_role(t[z]) in ("conj", "nummod") for z in fan[v.head]):
            continue
        if _other_antecedent(t, v.head) or _ambiguous_agent(t, h, noun):
            continue
        agreement = _agreement(noun)
        if not agreement:
            continue
        num, case = agreement
        if _feat(v, "Tense") == "Pres" and not _present_context(t, noun.head):
            continue
        plural = {"plur"} if "plur" in num else {"sing"}
        rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | num)
        if not rel:
            continue
        a, b = spans[h]
        if a < h and t[a].word == ",":
            a += 1
        if b > h + 1 and t[b - 1].word in (",", ";", "!", "?", "…", "."):
            b -= 1
        if (
            b - a > 10
            or b - h < 2
            or any(n.pos in ("SCONJ", "CCONJ", "PUNCT", "PART") or n.rel == "conj" for n in t[a:b])
        ):
            continue
        if v.lemma in ("быть", "смочь", "мочь") or _SCOPE.fullmatch(t[h].word):
            continue
        post = v.head < h
        if post and not (v.head + 2 == a and t[a - 1].word == ","):
            continue
        if not post and b != v.head:
            continue
        passive = _feat(v, "Voice") == "Pass"
        tense = _feat(v, "Tense")
        if tense not in ("Past", "Pres"):
            continue
        if passive and (tense != "Past" or _adjectival(v.word)):
            continue
        part = finite = None
        if v.rel == "acl" and _feat(v, "VerbForm") == "Part":
            if a != h or "Variant=Short" in v.feats or any(z.lemma == "который" for z in t):
                continue
            part = v.word
            if passive:
                aux = _inflect("был", {"VERB", "past"}, {"VERB", "past"} | num)
                shrt = _inflect(
                    v.word, {"PRTF", "past", "pssv", "perf"} | case | num, {"PRTS", "past", "pssv"} | num
                )
                if aux and shrt:
                    finite = aux + " " + shrt
            elif tense == "Past":
                finite = _inflect(
                    v.word, {"PRTF", "past", "actv"} | case | num, {"VERB", "past", "indc"} | num
                )
            else:
                finite = _inflect(
                    v.word,
                    {"PRTF", "pres", "actv"} | case | num,
                    {"VERB", "pres", "indc", "3per"} | plural,
                )
        elif (
            v.rel == "acl:relcl"
            and t[a].word.lower() == rel
            and t[a].head == h
            and _role(t[a]) == "nsubj"
        ):
            finite = _text(t, a + 1, h + 1)
            if passive and h == a + 2 and t[h - 1].lemma == "быть" and "Tense=Past" in t[h - 1].feats:
                part = _inflect(
                    v.word, {"PRTS", "past", "pssv", "perf"} | num, {"PRTF", "past", "pssv"} | num | case
                )
            elif h == a + 1 and tense == "Past":
                part = _inflect(
                    v.word, {"VERB", "past", "indc"} | num, {"PRTF", "past", "actv"} | num | case
                )
            elif h == a + 1 and tense == "Pres":
                part = _inflect(
                    v.word,
                    {"VERB", "pres", "indc", "3per"} | plural,
                    {"PRTF", "pres", "actv"} | num | case,
                )
        if not part or not finite:
            continue
        if post:
            if v.rel == "acl":
                yield _Rule(a, h + 1, rel + " " + finite, "finite", 1.2)
            else:
                yield _Rule(a, h + 1, part, "part", 1.2)
        if (
            noun.pos != "NOUN"
            or not noun.word.islower()
            or b - a > 6
            or any(x != h and _role(t[x]) not in ("punct", "case") for x in fan[v.head])
        ):
            continue
        modifier = part.lower() + " " + _text(t, h + 1, b)
        if post:
            if b < len(t) and t[b].word in (".", ";"):
                yield _Rule(v.head, b, modifier + " " + noun.word, "before", 1.4)
        elif v.head + 1 < len(t) and t[v.head + 1].word in (".", ";"):
            yield _Rule(a, v.head + 1, noun.word + ", " + modifier, "after", 1.3)
            yield _Rule(
                a,
                v.head + 1,
                noun.word + ", " + rel + " " + finite + " " + _text(t, h + 1, b),
                "after-finite",
                1.45,
            )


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
        for propose in (_parallel, _partforms):
            for r in propose(t, fan, spans):
                if not 0 <= r.a < r.b <= len(t) or locked.intersection(range(r.a, r.b)):
                    continue
                a, b = matches[r.a].start(), matches[r.b - 1].end()
                if any(blocked[off + a : off + b]) or re.search(r"[^\S ]|  ", s[a:b]):
                    continue
                v = _capital(r.output) if not a else r.output
                target = s[:a] + v + s[b:]
                e = local_edit(s, target, off, "expand-" + r.kind, r.cost)
                if e:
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
