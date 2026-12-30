"""Experimental, writer-only Russian grammatical alternations (S96).

This module produces proposals, not a certificate of semantic equivalence.
Models are optional, local and never downloaded. See research/meaning_constructions.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Callable

from .meaning_syntax import (
    SyntaxEdit, _HAZARD, _Node, _QUOTES, _TOKEN, _Tree, _agreement, _inflect, _load,
    _morphology, _subtree,
)

_NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")
_CASE = {"Acc": "accs", "Nom": "nomn", "Gen": "gent", "Dat": "datv", "Ins": "ablt", "Loc": "loct"}
_GENDER = {"Masc": "masc", "Fem": "femn", "Neut": "neut"}
_CHECK = Callable[[_Tree, int, int], bool]
_SPACES = " \u00a0\u202f"
_SPACING = str.maketrans({ch: " " for ch in _SPACES})


def _hazard(text: str) -> bool:
    # Normalize for validation alone. Original offsets, protected spans and
    # untouched source characters, including nonbreaking spaces, stay intact.
    return bool(_HAZARD.search(text.translate(_SPACING)))


@dataclass(frozen=True)
class _Rule:
    """Replace source tokens [a,b). The check sees the new tree and token span."""
    a: int
    b: int
    output: str
    kind: str
    cost: float
    check: _CHECK | None = None


def _feat(node: _Node, feature: str) -> str:
    return next((v.split("=", 1)[1] for v in node.feats.split("|") if v.startswith(feature + "=")), "")


def _role(node: _Node) -> str:
    return node.rel.partition(":")[0]


def _children(tree: _Tree, head: int, role: str):
    return [i for i, t in enumerate(tree) if t.head == head and _role(t) == role]


def _text(tree: _Tree, a: int, b: int) -> str:
    return " ".join(t.word for t in tree[a:b])


def _caps(value: str, original: str) -> str:
    return value[:1].upper() + value[1:] if original[:1].isupper() else value


def _number(t: _Node) -> set[str]:
    if _feat(t, "Number") == "Plur":
        return {"plur"}
    if _feat(t, "Number") != "Sing" or not (gender := _GENDER.get(_feat(t, "Gender"))):
        return set()
    return {"sing", gender}


def _change_case(t: _Node, target: str) -> str | None:
    """Inflect an attested, unambiguous noun or agreeing adjective."""
    current = _CASE.get(_feat(t, "Case"))
    if (not current or not (number := _number(t)) or t.word.isupper()
            or t.pos not in ("NOUN", "PROPN", "ADJ", "DET")):
        return None
    pos = "NOUN" if t.pos in ("NOUN", "PROPN") else "ADJF"
    forms = set()
    analyses = _morphology().parse(t.word)
    # Reuse an invariant surface form. An unnecessary round trip can turn a
    # marked superlative into another variant of the same adjective.
    lemmas = {p.normal_form for p in analyses if p.is_known and {current, pos, *number} <= p.tag.grammemes}
    if len(lemmas) != 1:
        return None
    if any(p.is_known and p.normal_form in lemmas and {target, pos, *number} <= p.tag.grammemes
           for p in analyses):
        if pos == "NOUN" or target != "accs" or not number & {"masc", "plur"}:
            return t.word
    if "Degree=Sup" in t.feats or t.word.casefold().startswith("наи"):
        return None
    for parsed in analyses:
        if not (parsed.is_known and {current, pos, *number} <= parsed.tag.grammemes):
            continue
        required = {target, *number}
        if pos == "ADJF" and target == "accs" and number & {"masc", "plur"}:
            if _feat(t, "Animacy") not in ("Anim", "Inan"):
                return None
            required.add(_feat(t, "Animacy").lower())
        new = parsed.inflect(required)
        if (new is not None and required <= new.tag.grammemes
                and new.normal_form == parsed.normal_form and new.tag.POS == pos):
            forms.add(new.word if "ё" in t.word.lower() else new.word.replace("ё", "е"))
    return _caps(forms.pop(), t.word) if len(forms) == 1 else None


def _np(tree: _Tree, head: int, target: str) -> tuple[tuple[int, ...], str] | None:
    """Change only the case-bearing spine. Keep dependent genitives intact."""
    ids = _subtree(tree, head)
    if not ids or len(ids) > 10 or tree[head].pos not in ("NOUN", "PROPN"):
        return None
    agreement = {head}
    forms = []
    for i in ids:
        n = tree[i]
        if i != head and (n.pos not in ("NOUN", "PROPN", "ADJ", "DET")
                          or _role(n) not in ("nmod", "amod", "det", "flat")):
            return None
        if n.head == head and _role(n) in ("amod", "det", "flat"):
            if _feat(n, "Case") != _feat(tree[head], "Case"):
                return None
            agreement.add(i)
    for i in ids:
        t = tree[i]
        if i not in agreement:
            if t.head in agreement and (_role(t) != "nmod" or _feat(t, "Case") != "Gen"):
                return None
            forms.append(t.word)
            continue
        if not (w := _change_case(t, target)):
            return None
        if i == 0 and t.pos != "PROPN" and not t.named:
            w = w[:1].lower() + w[1:]
        forms.append(w)
    return ids, " ".join(forms)


def _replace(sentence: str, spans: tuple[re.Match, ...], rule: _Rule) -> str:
    left = sentence[:spans[rule.a].start()]
    right = sentence[spans[rule.b-1].end():]
    value = rule.output
    # Reuse unchanged token sequences verbatim, including any nonbreaking
    # spaces between them. Never generate an alternative from spacing alone.
    original = spans[rule.a:rule.b]
    proposed = tuple(_TOKEN.finditer(value))
    prefix = 0
    limit = min(len(original), len(proposed))
    while prefix < limit and original[prefix].group() == proposed[prefix].group():
        prefix += 1
    suffix = 0
    while suffix < limit-prefix and original[-1-suffix].group() == proposed[-1-suffix].group():
        suffix += 1
    if suffix > 1:
        value = value[:proposed[-suffix].start()] + sentence[original[-suffix].start():original[-1].end()]
    if prefix > 1:
        value = sentence[original[0].start():original[prefix-1].end()] + value[proposed[prefix-1].end():]
    if not left:
        value = _caps(value, sentence)
    elif value.startswith(","):
        left = left.rstrip(_SPACES)
    elif left[-1] not in _SPACES + "(«":
        left += " "
    return left + value + right


def _anchors(tree: _Tree, start: int, stop: int) -> set[int]:
    """External governors of changed words, aligned to the omitted interval."""
    return {t.head if t.head < start else t.head-(stop-start)
            for t in tree[start:stop] if t.pos != "PUNCT" and not start <= t.head < stop}


def _outside(tree: _Tree, parsed: _Tree, a: int, b: int, end: int) -> bool:
    """Unedited content must retain its external syntactic attachments."""
    shift = end-b
    for i, t in enumerate(tree):
        if a <= i < b or t.pos == "PUNCT":
            continue
        j = i if i < a else i+shift
        updated = parsed[j]
        if t.word != updated.word or t.pos != updated.pos:
            return False
        if a <= t.head < b:
            if not a <= updated.head < end:
                return False
        elif updated.head != (t.head if t.head < a else t.head+shift):
            return False
        if t.rel != updated.rel and not (a <= t.head < b and {t.rel, updated.rel} in (
            {"acl", "ccomp"}, {"acl", "advcl"},
        )):
            return False
        if (a <= t.head < b and tree[t.head].pos == "VERB"
                and parsed[updated.head].pos != "VERB" and t.rel not in ("ccomp", "advcl")):
            return False
        if _feat(t, "Case") != _feat(updated, "Case"):
            return False
    return True


def _frozen(words: tuple[str, ...]) -> set[int] | None:
    # Nested quotes and parentheticals must remain locked until their outer
    # delimiter closes. Reject ill-formed boundaries rather than guessing.
    closes = {"«": "»", "(": ")", "[": "]", "{": "}", "“": "”", "„": "“", "‘": "’", '"': '"'}
    closes.update({"'": "'", "‹": "›"})
    stack = []
    locked = set()
    for i, w in enumerate(words):
        if stack or w in closes or _QUOTES.fullmatch(w):
            locked.add(i)
        if stack and w == stack[-1]:
            stack.pop()
        elif w in closes:
            stack.append(closes[w])
        elif _QUOTES.fullmatch(w) or w == "›":
            return None
    return None if stack else locked


def _connectives(tree: _Tree):
    """Distinguish conjunctions from particles and parenthetic adverbs."""
    words = tuple(t.word.casefold() for t in tree)
    for i, t in enumerate(tree):
        left = not i or words[i-1] in (",", ";")
        separated = i and words[i] == "но" and i+1 < len(tree) and words[i+1] == ","
        if not left or i+1 >= len(tree) or (tree[i+1].pos == "PUNCT" and not separated):
            continue
        if words[i] in ("но", "однако"):
            if t.pos not in ("CCONJ", "ADV") or (i and t.rel not in ("cc", "parataxis")):
                continue
            if (i and any(w in ("не", "только", "ни") for w in words[:i])) or words[i+1] == "и":
                continue
            value = "но" if words[i] == "однако" else "однако"
            yield _Rule(i, i+1, value, "adversative", 0.6)
            continue
        if t.rel not in ("mark", "fixed") and t.pos != "SCONJ":
            continue
        if i and ("не" in words[:i] or tree[0].pos == "ADV" and tree[0].rel in ("advmod", "parataxis")):
            continue
        if words[i] == "поскольку":
            width = 1
        elif words[i:i+2] in (("так", "как"), ("потому", "что")):
            width = 2
        else:
            continue
        if i+width >= len(tree) or words[i+width] in ("и", "бы", ","):
            continue
        source = " ".join(words[i:i+width])
        for option in ("поскольку", "так как", "потому что"):
            if option != source and not (i == 0 and option == "потому что"):
                yield _Rule(i, i+width, option, "causal", 0.65)


def _years(tree: _Tree):
    """A four-digit calendar year may carry the elided noun's case ending."""
    words = tuple(t.word.casefold() for t in tree)
    for i, w in enumerate(words):
        if not i or not (m := re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})(-м|-му|-го)?", w)):
            continue
        if i >= 2 and words[i-2] in ("с", "от", "по") and words[i-1].isdecimal():
            continue
        if words[i-1] in ("в", "к") and tree[i-1].pos == "ADP":
            noun, suffix = ("году", "-му" if words[i-1] == "к" else "-м")
        elif words[i-1] in ("с", "до", "после") and tree[i-1].pos == "ADP":
            noun, suffix = ("года", "-го")
        elif (tree[i-1].lemma in ("январь", "февраль", "март", "апрель", "май", "июнь",
                                     "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь",
                                     "осень", "зима", "весна", "лето")
              or (i >= 2 and words[i-2] in ("в", "к") and tree[i-1].lemma in ("начало", "конец", "середина"))):
            noun, suffix = ("года", "-го")
        else:
            continue
        # A standalone ordinal may refer to a numbered object. Only restore
        # the missing noun after an explicit calendar marker.
        if (m[2] == suffix and tree[i-1].pos == "NOUN"
                and tree[i-1].lemma not in ("начало", "конец", "середина")
                and (i+1 == len(tree) or tree[i+1].pos not in ("NOUN", "PROPN", "NUM", "ADJ"))):
            yield _Rule(i, i+1, f"{m[1]} {noun}", "year-full", 0.5)
        if not m[2] and i+1 < len(tree) and words[i+1] == noun:
            if i+2 < len(tree) and (words[i+2] in ("по", "до", "рождения")
                                   or tree[i+2].pos == "NOUN" and _feat(tree[i+2], "Case") in ("Loc", "Dat", "Gen")):
                continue
            yield _Rule(i, i+2, m[1]+suffix, "year-case", 1.1)


def _quantities(tree: _Tree):
    """Do not convert digits to words or alter inclusive/exclusive boundaries."""
    words = tuple(t.word.casefold() for t in tree)
    for i, w in enumerate(words):
        if w not in ("более", "менее", "свыше") or (i and (
            words[i-1] in ("не", "ни", "чуть", "немного", "еще", "ещё")
            or tree[i-1].pos in ("ADP", "PART") or tree[i-1].rel == "fixed"
        )):
            continue
        j = i + 1
        if j < len(tree) and words[j] == "чем":
            j += 1
        if (j+1 >= len(tree) or not re.fullmatch(r"[1-9][0-9]{0,8}", words[j])
                or tree[j+1].pos not in ("NOUN", "NUM") or _feat(tree[j+1], "Case") != "Gen"):
            continue
        # The counted noun is unchanged in the two constructions only if its
        # nominative/accusative numeral would also require the plural genitive.
        n = int(words[j])
        if n % 10 in (1, 2, 3, 4) and n % 100 not in (11, 12, 13, 14):
            continue
        if _feat(tree[j+1], "Number") != "Plur":
            continue
        candidates = ("менее", "менее чем") if w == "менее" else ("более", "более чем", "свыше")
        for value in candidates:
            if value != " ".join(words[i:j]):
                yield _Rule(i, j, value, "bound", 0.7)


def _lower_limit(tree: _Tree):
    """Both lower bounds are inclusive. Require stable numeral agreement."""
    for i, t in enumerate(tree):
        source = _text(tree, i, i+2).casefold()
        if (source not in ("не менее", "как минимум") or i+3 >= len(tree)
                or i and tree[i-1].pos in ("PART", "ADP")
                or not re.fullmatch(r"[1-9][0-9]{0,8}", tree[i+2].word)):
            continue
        n = int(tree[i+2].word)
        noun = tree[i+3]
        if (n % 10 in (1, 2, 3, 4) and n % 100 not in (11, 12, 13, 14)
                or noun.pos != "NOUN" or _feat(noun, "Number") != "Plur"
                or _feat(noun, "Case") != "Gen" or _role(noun) not in ("nsubj", "obj")
                or any(x.head == noun.head and x.pos == "PART" for x in tree[:i])):
            continue
        target = "как минимум" if source == "не менее" else "не менее"
        yield _Rule(i, i+4, target + " " + _text(tree, i+2, i+4), "lower-limit", 1.0,
                    lambda ts, a, b, role=_role(noun):
                        _role(ts[b-1]) == role and ts[b-1].pos == "NOUN"
                        and _feat(ts[b-1], "Case") == "Gen")


def _prepositions(tree: _Tree):
    words = tuple(t.word.casefold() for t in tree)
    for i, t in enumerate(tree):
        if i+1 >= len(tree):
            continue
        if words[i] in ("согласно", "по") and t.pos == "ADP" and t.rel == "case" and t.head > i:
            host = tree[t.head]
            if (host.lemma in ("данные", "сведение", "информация", "сообщение", "оценка")
                    and _feat(host, "Case") == "Dat"
                    and any(n.word == "," for n in tree[t.head+1:t.head+10])):
                yield _Rule(i, i+1, "по" if words[i] == "согласно" else "согласно", "source", 0.7)
            continue
        if t.pos != "ADP" or i+2 >= len(tree):
            continue
        if words[i] == "для" and t.rel == "case" and i < t.head < i+4:
            purpose = tree[t.head]
            if (purpose.pos == "NOUN" and _feat(purpose, "Case") == "Gen"
                    and purpose.lemma.endswith(("ние", "тие", "ация")) and purpose.rel == "obl"
                    and 0 <= purpose.head < i and tree[purpose.head].pos == "VERB"
                    and (i == purpose.head+1 or tree[i-1].head == purpose.head
                         and _feat(tree[i-1], "Case") in ("Ins", "Loc"))):
                yield _Rule(i, i+1, "с целью", "purpose", 1.15)
                yield _Rule(i, i+1, "в целях", "purpose", 1.3)
        if words[i:i+2] == ("в", "ходе"):
            head = tree[t.head]
            if (t.head > i+1 and head.lemma.endswith(("ние", "тие", "ция", "ство"))
                    and "Case=Gen" in head.feats and head.rel == "obl"):
                yield _Rule(i, i+2, "во время", "event", 1.25)
        if words[i:i+2] == ("в", "результате") or words[i] == "вследствие":
            noun = i+2 if words[i] == "в" else i+1
            if (t.head not in (i+1, noun) or tree[noun].pos != "NOUN"
                    or "Case=Gen" not in tree[noun].feats or tree[t.head].rel != "obl"):
                continue
            predicate = tree[t.head].head
            # Exclude instrumental readings under participles. In these
            # contexts a result may describe the method of obtaining data.
            if predicate >= 0 and ("VerbForm=Fin" in tree[predicate].feats
                                   or _children(tree, predicate, "aux")):
                value = "вследствие" if words[i] == "в" else "в результате"
                yield _Rule(i, noun, value, "cause", 0.95)
        if words[i:i+2] in (("с", "целью"), ("в", "целях")):
            if (tree[i+2].pos == "NOUN" and _feat(tree[i+2], "Case") == "Gen"
                    and tree[i+2].lemma.endswith(("ние", "тие", "ция"))):
                value = "в целях" if words[i] == "с" else "с целью"
                yield _Rule(i, i+2, value, "purpose", 0.8)
        if words[i:i+2] in (("в", "течение"), ("на", "протяжении")):
            if (not i+2 <= t.head <= i+4 or tree[t.head].rel != "obl"
                    or tree[t.head].lemma not in ("час", "день", "месяц", "год", "неделя", "десятилетие", "век")):
                continue
            parent = tree[t.head].head
            if (parent < 0 or "VerbForm=Fin" not in tree[parent].feats
                    or "Aspect=Imp" not in tree[parent].feats
                    or any(k.head == parent and (k.rel in ("xcomp", "ccomp") or k.pos == "PART") for k in tree)):
                continue
            value = "на протяжении" if words[i] == "в" else "в течение"
            yield _Rule(i, i+2, value, "duration", 1.25)


def _check_roles(actor: int, patient: int, predicate: int, passive: bool) -> _CHECK:
    def valid(tree: _Tree, start: int, end: int) -> bool:
        if start+max(actor, patient, predicate) >= end:
            return False
        a, b, v = tree[start+actor], tree[start+patient], tree[start+predicate]
        if v.pos != "VERB" or a.head != b.head or a.head != start+predicate:
            return False
        if passive:
            # SynTagRus 2.5 often emits plain obl rather than obl:agent.
            # Only the forward direction has an independently known actor.
            return (_feat(a, "Case") == "Ins" and _role(a) == "obl"
                    and _feat(b, "Case") == "Nom" and _role(b) == "nsubj"
                    and "Voice=Pass" in v.feats and "Variant=Short" in v.feats)
        return (_feat(a, "Case") == "Nom" and _role(a) == "nsubj"
                and _feat(b, "Case") == "Acc" and _role(b) == "obj"
                and "Tense=Past" in v.feats and "VerbForm=Fin" in v.feats)
    return valid


def _voice(tree: _Tree):
    """Keep both semantic arguments explicit and use the same perfective lexeme."""
    for v, t in enumerate(tree):
        if (t.pos != "VERB" or t.rel not in ("root", "ccomp", "advcl")
                or "Tense=Past" not in t.feats or "Aspect=Perf" not in t.feats
                or any("VerbForm=Conv" in n.feats for n in tree)
                or any(n.head == v and (n.rel in ("conj", "iobj", "ccomp", "xcomp", "advcl")
                                        or n.pos == "PART") for n in tree)):
            continue
        subjects = _children(tree, v, "nsubj")
        if len(subjects) != 1:
            continue
        s = subjects[0]
        if _feat(tree[s], "Case") != "Nom":
            continue
        if "VerbForm=Fin" in t.feats and "Voice=Act" in t.feats:
            objects = _children(tree, v, "obj")
            if len(objects) != 1 or _feat(tree[objects[0]], "Case") != "Acc":
                continue
            o = objects[0]
            subj, obj = _np(tree, s, "ablt"), _np(tree, o, "nomn")
            if not subj or not obj or any(tree[k].lemma in ("свой", "себя") for k in obj[0]):
                continue
            left, right = sorted((subj[0], obj[0]))
            if left[-1]+1 != v or right[0] != v+1:
                continue
            if not (number := _number(tree[o])):
                continue
            aux = _inflect("был", {"VERB", "past"}, {"VERB", "past", "indc"} | number)
            part = _inflect(t.word, {"VERB", "past", "perf", "tran"},
                            {"PRTS", "past", "pssv", "perf"} | number)
            if not aux or not part:
                continue
            who = len(obj[0])+2+subj[0].index(s)
            what = obj[0].index(o)
            check = _check_roles(who, what, len(obj[0])+1, True)
            yield _Rule(left[0], right[-1]+1, f"{obj[1]} {aux} {part} {subj[1]}",
                        "passive", 1.65, check)
        elif "Voice=Pass" in t.feats and "Variant=Short" in t.feats:
            agents = [i for i, t in enumerate(tree) if t.head == v and t.rel == "obl:agent"]
            if len(agents) != 1 or _feat(tree[agents[0]], "Case") != "Ins":
                continue
            a = agents[0]
            subj, obj = _np(tree, a, "nomn"), _np(tree, s, "accs")
            if (not subj or not obj or v == 0 or tree[v-1].lemma != "быть"
                    or _role(tree[v-1]) != "aux" or "Tense=Past" not in tree[v-1].feats):
                continue
            left, right = sorted((subj[0], obj[0]))
            if left[-1]+2 != v or v+1 != right[0] or not (number := _number(tree[a])):
                continue
            form = _inflect(t.word, {"PRTS", "past", "perf", "pssv"},
                            {"VERB", "past", "indc", "perf"} | number)
            if form:
                check = _check_roles(subj[0].index(a), len(subj[0])+1+obj[0].index(s), len(subj[0]), False)
                yield _Rule(left[0], right[-1]+1, f"{subj[1]} {form} {obj[1]}", "active", 1.4, check)


def _relative(tree: _Tree):
    """Extend the earlier past-subject rule to present and passive relatives."""
    for i, t in enumerate(tree):
        if (t.pos != "VERB" or _role(t) != "acl" or t.head < 0 or t.head >= i
                or tree[t.head].pos not in ("NOUN", "PROPN") or not (agr := _agreement(tree[t.head]))
                or any(n.head == i and n.rel in ("conj", "cc", "mark") for n in tree)):
            continue
        number, modifiers = agr
        if "Tense=Pres" in t.feats:
            parent = tree[t.head].head
            if (parent < 0 or "Tense=Pres" not in tree[parent].feats
                    or "VerbForm=Fin" not in tree[parent].feats):
                continue
        if t.rel == "acl:relcl" and i >= 2:
            passive = "Voice=Pass" in t.feats and "Variant=Short" in t.feats
            j = i-2 if passive else i-1
            if (not j or tree[j-1].word != "," or _role(tree[j]) != "nsubj"
                    or tree[j].head != i or tree[j].lemma != "который"
                    or "Case=Nom" not in tree[j].feats):
                continue
            if passive and tree[i-1].lemma == "быть" and "Tense=Past" in tree[i-1].feats:
                new = _inflect(t.word, {"PRTS", "past", "perf", "pssv"} | number,
                               {"PRTF", "past", "perf", "pssv"} | number | modifiers)
            elif ("Tense=Pres" in t.feats and "VerbForm=Fin" in t.feats
                  and not t.word.casefold().endswith(("ся", "сь"))):
                new = _inflect(t.word, {"VERB", "pres", "indc", "3per"},
                               {"PRTF", "pres", "actv"} | number | modifiers)
            else:
                continue
            if new:
                yield _Rule(j, i+1, new, "attributive", 1.15,
                            lambda ts, a, b: ts[a].rel == "acl" and "VerbForm=Part" in ts[a].feats)
        if (t.rel == "acl" and i and tree[i-1].word == "," and "VerbForm=Part" in t.feats
                and "Tense=Pres" in t.feats and "Voice=Act" in t.feats
                and "Variant=Short" not in t.feats and i+1 < len(tree) and tree[i+1].pos != "PUNCT"):
            rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | number)
            count = {"plur"} if "plur" in number else {"sing"}
            finite = _inflect(t.word, {"PRTF", "pres", "actv"} | number | modifiers,
                              {"VERB", "indc", "pres", "3per"} | count)
            if rel and finite:
                yield _Rule(i, i+1, f"{rel} {finite}", "relative-present", 1.15,
                            lambda ts, a, b: b-a == 2 and ts[a].head == a+1
                            and ts[a].rel == "nsubj" and ts[a+1].rel == "acl:relcl")


def _coordination(tree: _Tree):
    """Propose an additive connector only for parallel dependents."""
    if any(n.word.casefold() in ("между", "не", "ни", "или", "либо", "последовательно", "соответственно",
                                 "затем", "потом", "сначала", "оба", "обе", "вместе") for n in tree):
        return
    for i, t in enumerate(tree):
        if t.rel != "cc" or not i or t.head <= i:
            continue
        right = tree[t.head]
        if right.rel != "conj" or right.head < 0 or right.head >= i:
            continue
        left = tree[right.head]
        if (right.pos != left.pos or any(n.head == t.head and _role(n) in ("nsubj", "cc")
                                        and j != i for j, n in enumerate(tree))):
            continue
        if left.pos == "VERB":
            if ("VerbForm=Fin" not in left.feats or "VerbForm=Fin" not in right.feats
                    or any(_feat(left, k) != _feat(right, k) for k in ("Aspect", "Tense", "Number", "Gender"))
                    or not _children(tree, right.head, "nsubj")
                    or any(n.pos == "PART" and n.head in (right.head, t.head) for n in tree)):
                continue
        elif left.pos == "NOUN":
            if (_role(left) != "obj" or _feat(left, "Case") != _feat(right, "Case")
                    or any(n.head in (right.head, t.head) and _role(n) in ("det", "case", "nummod", "flat", "acl")
                           for n in tree)):
                continue
        else:
            continue
        if (t.word.casefold() == "и" and tree[i-1].pos != "PUNCT"
                and (left.pos != "VERB" or _children(tree, right.head, "obj")
                     and _children(tree, t.head, "obj"))):
            yield _Rule(i, i+1, ", а также", "additive", 1.45)
        if (t.word.casefold() == "а" and tree[i-1].word == "," and i+1 < len(tree)
                and tree[i+1].word.casefold() == "также"):
            yield _Rule(i-1, i+2, "и", "simple-and", 1.05)


def _relative_location(tree: _Tree):
    """Expand a locative relative using the antecedent's own preposition."""
    for v, pred in enumerate(tree):
        if pred.rel != "acl:relcl" or pred.head < 0:
            continue
        antecedent = tree[pred.head]
        if (antecedent.pos != "NOUN" or "Case=Loc" not in antecedent.feats
                or not (number := _number(antecedent))):
            continue
        marks = _children(tree, pred.head, "case")
        if len(marks) != 1 or (prep := tree[marks[0]].word.casefold()) not in ("в", "на"):
            continue
        i = pred.head+2
        if not i < v or tree[i-1].word != ",":
            continue
        if tree[i].head == v and tree[i].word.casefold() == "где" and tree[i].rel == "advmod":
            pronoun = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "loct"} | number)
            if pronoun:
                yield _Rule(i, i+1, f"{prep} {pronoun}", "locative-full", 0.9,
                            lambda ts, a, b: b-a == 2 and ts[a].head == a+1
                            and ts[a+1].lemma == "который" and "Case=Loc" in ts[a+1].feats)
        if (i+1 < v and tree[i].word.casefold() == prep and tree[i].head == i+1
                and tree[i+1].head == v and tree[i+1].lemma == "который"
                and "Case=Loc" in tree[i+1].feats and _role(tree[i+1]) == "obl"):
            yield _Rule(i, i+2, "где", "locative-short", 0.9,
                        lambda ts, a, b: ts[a].rel == "advmod" and ts[ts[a].head].rel == "acl:relcl")


def _profession(tree: _Tree):
    """Alternate instrumental role and the governed genitive of в качестве."""
    for i, t in enumerate(tree):
        if (t.lemma not in ("работать", "служить") or t.pos != "VERB"
                or "VerbForm=Fin" not in t.feats or not _children(tree, i, "nsubj")):
            continue
        for n in _children(tree, i, "obl"):
            noun = tree[n]
            if noun.pos != "NOUN" or "Animacy=Anim" not in noun.feats or n <= i:
                continue
            if (i+1 == n and "Case=Ins" in noun.feats
                    and not _children(tree, n, "case") and not _children(tree, n, "conj")):
                if new := _change_case(noun, "gent"):
                    yield _Rule(n, n+1, "в качестве " + new, "role-genitive", 1.2,
                                lambda ts, a, b: "Case=Gen" in ts[b-1].feats and ts[b-1].rel == "obl")
            elif (n == i+3 and _text(tree, n-2, n).casefold() == "в качестве"
                  and "Case=Gen" in noun.feats and not _children(tree, n, "conj")):
                if new := _change_case(noun, "ablt"):
                    yield _Rule(n-2, n+1, new, "role-instrumental", 0.85,
                                lambda ts, a, b: "Case=Ins" in ts[a].feats and ts[a].rel == "obl")


def _including(tree: _Tree):
    """Expand one grammatically unambiguous example in a nominal series."""
    for i in range(2, len(tree)-3):
        if tree[i-1].word != "," or _text(tree, i, i+3).casefold() != "в том числе":
            continue
        noun = tree[i+2].head
        if noun < i+3 or tree[noun].rel != "conj" or tree[noun].head < 0:
            continue
        source = tree[tree[noun].head]
        if (_role(source) not in ("obj", "nsubj") or _feat(source, "Number") != "Plur"
                or _feat(source, "Case") not in ("Nom", "Acc")
                or _feat(tree[noun], "Case") != _feat(source, "Case")
                or tree[noun].pos != "NOUN"):
            continue
        end = next((k for k in range(i+3, len(tree)) if tree[k].pos == "PUNCT"), len(tree))
        if not noun < end or any(k != noun and tree[k].head != noun for k in range(i+3, end)):
            continue
        modifiers = range(i+3, noun)
        if any(tree[k].rel != "amod" for k in modifiers):
            continue
        if any(tree[k].rel != "nmod" or _feat(tree[k], "Case") != "Gen" for k in range(noun+1, end)):
            continue
        forms = [_change_case(tree[k], "accs") for k in range(i+3, noun+1)]
        if all(forms):
            yield _Rule(i, noun+1, "включая " + " ".join(forms), "including", 1.25)


def _complements(tree: _Tree):
    """Finite declaratives governed by attested verbs of speech."""
    # Subset of the S96 inventory, frames attested in original sentences.
    # Exclude думать and other predicates that contrast topic and belief.
    governors = {
        "говорить", "говориться", "рассказать", "рассказывать", "напомнить", "объявить",
        "писать", "сказать", "сообщить", "сообщать", "упоминать", "заявить", "заявлять",
    }
    for i, t in enumerate(tree):
        if t.lemma not in governors or t.pos != "VERB" or "VerbForm=Fin" not in t.feats:
            continue
        if any(n.head == i and n.pos == "PART" for n in tree):
            continue
        short = _text(tree, i+1, i+3) == ", что"
        long = _text(tree, i+1, i+5) == "о том , что"
        if not (short or long):
            continue
        j = i+2 if short else i+4
        v = tree[j].head
        if (tree[j].rel != "mark" or v <= j or tree[v].pos not in ("VERB", "ADJ")
                or not any("VerbForm=Fin" in n.feats for n in (tree[v], *(tree[k] for k in _children(tree, v, "aux"))))):
            continue
        # A parser may label an interrogative or relative что as a conjunction
        # even when it fills an argument slot. Demand an explicit subject.
        if (not _children(tree, v, "nsubj") or tree[v].lemma in governors
                or any(x.lemma == "что" for x in tree[max(0, i-4):i])):
            continue
        if short and tree[v].head == i and tree[v].rel == "ccomp":
            yield _Rule(i, j+1, t.word + " о том, что", "complement-full", 1.25,
                        lambda ts, a, b: ts[b-1].rel == "mark" and ts[ts[b-1].head].head == a+2)
        elif long and tree[v].head == i+2 and tree[v].rel == "acl" and tree[i+2].head == i:
            yield _Rule(i, j+1, t.word + ", что", "complement-short", 0.85,
                        lambda ts, a, b: ts[b-1].rel == "mark" and ts[ts[b-1].head].rel == "ccomp")


def _supplements(tree: _Tree):
    """Optional focus marker on an existing additive connector, or a time."""
    words = tuple(t.word.casefold() for t in tree)
    for i, t in enumerate(tree):
        if (words[i:i+4] == ("в", "том", "числе", "и") and i+4 < len(tree)
                and "и" not in words[i+4:i+8]):
            yield _Rule(i, i+4, _text(tree, i, i+3), "additive-short", 0.65)
        if (words[i:i+3] == ("а", "также", "и") and i+3 < len(tree)
                and "и" not in words[i+3:i+7]):
            yield _Rule(i, i+3, _text(tree, i, i+2), "additive-short", 0.7)
        if words[i:i+3] == ("в", "настоящее", "время"):
            if ((t.rel == "advmod" and tree[i+2].rel == "fixed" or tree[i+2].rel == "obl")
                    and i+3 < len(tree) and "Case=Gen" not in tree[i+3].feats):
                yield _Rule(i, i+3, "сейчас", "deictic", 0.9)
        if words[i] == "около" and i+1 < len(tree) and re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", words[i+1]):
            yield _Rule(i, i+1, "примерно в", "time-approx", 0.65)
        if (words[i:i+2] == ("примерно", "в") and i+2 < len(tree)
                and re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", words[i+2])):
            yield _Rule(i, i+2, "около", "time-approx", 0.65)
        if i and tree[i-1].word != ",":
            continue
        if words[i:i+2] == ("например", ","):
            yield _Rule(i, i+1, "к примеру", "example", 0.8)
        elif words[i:i+3] == ("к", "примеру", ","):
            yield _Rule(i, i+2, "например", "example", 0.8)
        if words[i:i+3] == ("кроме", "того", ","):
            yield _Rule(i, i+2, "помимо этого", "additive-intro", 0.85)
        elif words[i:i+3] == ("помимо", "этого", ","):
            yield _Rule(i, i+2, "кроме того", "additive-intro", 0.85)


def _legal_basis(tree: _Tree):
    """Dat after согласно, instrumental after в соответствии с."""
    norms = {
        "договор", "закон", "законодательство", "инструкция", "конституция", "норма", "план",
        "положение", "поручение", "постановление", "правило", "приказ", "пункт", "регламент",
        "распоряжение", "решение", "требование", "указ", "условие",
    }
    for i, t in enumerate(tree):
        short = t.word.casefold() == "согласно"
        long = _text(tree, i, i+3).casefold() == "в соответствии с"
        if not (short or long):
            continue
        first = i+(1 if short else 3)
        noun = first
        while noun < len(tree) and noun-first <= 2 and tree[noun].pos in ("ADJ", "DET"):
            noun += 1
        if (noun >= len(tree) or tree[noun].pos != "NOUN" or tree[noun].lemma not in norms
                or _children(tree, noun, "conj")):
            continue
        if any(tree[j].head != noun for j in range(first, noun)):
            continue
        if any(_feat(tree[j], "Case") != ("Dat" if short else "Ins") for j in range(first, noun+1)):
            continue
        forms = [_change_case(tree[j], "ablt" if short else "datv") for j in range(first, noun+1)]
        if all(forms):
            phrase = ("в соответствии с " if short else "согласно ") + " ".join(forms)
            yield _Rule(i, noun+1, phrase, "legal-basis", 0.9,
                        lambda ts, a, b, goal=("Ins" if short else "Dat"):
                            ts[b-1].pos == "NOUN" and _feat(ts[b-1], "Case") == goal)


def _approximate(tree: _Tree):
    """Switch an approximate count from a preposition to an adverb."""
    for i, t in enumerate(tree):
        if (i+2 >= len(tree) or t.word.casefold() != "около" or t.rel != "case"
                or not re.fullmatch(r"[1-9][0-9]{0,8}", tree[i+1].word)
                or tree[i+2].pos != "NOUN" or _feat(tree[i+2], "Case") != "Gen"
                or (i and tree[i-1].pos in ("ADP", "PART"))):
            continue
        n = int(tree[i+1].word)
        # Work only in a simple nominal count without overt case agreement
        # on other modifiers. Exclude 1 endings that can trigger verbal agreement.
        if (n % 10 == 1 and n % 100 != 11 or t.head not in (i+1, i+2)
                or any(c.head == i+2 and _role(c) in ("amod", "det", "conj") for c in tree)):
            continue
        few = n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)
        old = tree[i+2]
        # Do not reinflect invariant counting forms such as «25 человек».
        if (_feat(old, "Number") != "Plur" or old.lemma in ("час", "минута", "секунда")
                or _role(old) not in ("nsubj", "obj")):
            continue
        form = _inflect(old.word, {"NOUN", "gent", "plur"}, {"NOUN", "gent", "sing"}) if few else old.word
        if form:
            phrase = f"примерно {tree[i+1].word} {form}"
            yield _Rule(i, i+3, phrase, "approximate", 1.0,
                        lambda ts, a, b: ts[b-1].pos == "NOUN" and "Case=Gen" in ts[b-1].feats)


def _purpose_clause(tree: _Tree):
    """Alternate explicit and bare goal marking in adverbial clauses."""
    for i, n in enumerate(tree):
        if i < 1 or n.word.casefold() != "чтобы" or n.rel != "mark" or n.head <= i:
            continue
        verb = tree[n.head]
        if verb.pos != "VERB" or "VerbForm=Inf" not in verb.feats:
            continue
        if i >= 4 and _text(tree, i-3, i) == "для того ,":
            if (verb.rel in ("acl", "advcl") and verb.head == i-2 and tree[i-2].head == i-4
                    and tree[i-4].pos == "VERB" and tree[i-2].rel == "obl"):
                yield _Rule(i-4, i+1, tree[i-4].word + ", чтобы", "goal-short", 0.85,
                            lambda ts, a, b: ts[b-1].rel == "mark" and ts[ts[b-1].head].head == a)
        elif (i >= 2 and tree[i-1].word == "," and verb.rel == "advcl" and verb.head == i-2
              and tree[verb.head].pos == "VERB" and not any(
                  p.pos == "PART" and p.head in (verb.head, n.head) for p in tree)):
            yield _Rule(i-2, i+1, tree[i-2].word + " для того, чтобы", "goal-full", 1.25,
                        lambda ts, a, b: ts[b-1].rel == "mark" and ts[ts[b-1].head].head == a+2)


def _local_check(tree: _Tree, parsed: _Tree, rule: _Rule, end: int) -> bool:
    """Fallback only for unambiguous functional slots, never for a role change."""
    if rule.kind in ("year-case", "year-full"):
        # In a year ellipsis the parser often treats the ordinal as an adjective
        # of the following noun. The rule independently licenses calendar use.
        return True
    if rule.kind not in ("source", "adversative", "bound", "cause", "duration", "purpose",
                         "example", "time-approx", "additive-intro", "event", "deictic", "legal-basis"):
        return False
    for i, n in enumerate(tree):
        if rule.a <= i < rule.b:
            continue
        j = i if i < rule.a else i + end-rule.b
        u = parsed[j]
        important = ("root", "nsubj", "obj", "iobj", "ccomp", "xcomp")
        if rule.kind == "bound" and i in (rule.b, rule.b+1) and {n.rel, u.rel} <= {"nsubj", "obl"}:
            continue
        if n.pos not in ("VERB", "AUX") and _role(n) not in important and _role(u) not in important:
            continue
        if n.pos != u.pos or (_role(n) in important or _role(u) in important) and _role(n) != _role(u):
            return False
        if (n.head < rule.a or n.head >= rule.b) and u.head != (n.head if n.head < rule.a else n.head+end-rule.b):
            return False
    return True


def _modified_relative(tree: _Tree):
    """Preserve an intervening adverb or negation in either direction."""
    for v, t in enumerate(tree):
        if (t.pos != "VERB" or _role(t) != "acl" or t.head < 0 or t.head >= v or v < 3
                or tree[t.head].pos not in ("NOUN", "PROPN") or not (agr := _agreement(tree[t.head]))
                or "Tense=Past" not in t.feats or any(n.head == v and n.rel in (
                    "conj", "cc", "mark", "aux", "aux:pass") for n in tree)):
            continue
        adverb = tree[v-1]
        if (adverb.rel != "advmod" or adverb.head != v or _subtree(tree, v-1) != (v-1,)
                or adverb.pos != "ADV" and adverb.word != "не"):
            continue
        number, modifiers = agr
        if (t.rel == "acl:relcl" and tree[v-3].word == "," and tree[v-2].lemma == "который"
                and tree[v-2].head == v and tree[v-2].rel == "nsubj" and "Case=Nom" in tree[v-2].feats):
            form = _inflect(t.word, {"VERB", "past", "indc"} | number,
                            {"PRTF", "past", "actv"} | number | modifiers)
            if form and v+1 < len(tree) and tree[v+1].pos != "PUNCT":
                yield _Rule(v-2, v+1, f"{adverb.word} {form}", "modified-participle", 1.1,
                            lambda ts, a, b: ts[a].head == b-1 and ts[b-1].rel == "acl")
        elif t.rel == "acl" and tree[v-2].word == "," and "Voice=Act" in t.feats:
            pronoun = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | number)
            form = _inflect(t.word, {"PRTF", "past", "actv"} | number | modifiers,
                            {"VERB", "past", "indc"} | number)
            if form and pronoun:
                yield _Rule(v-1, v+1, f"{pronoun} {adverb.word} {form}", "modified-relative", 1.1,
                            lambda ts, a, b: ts[a].rel == "nsubj" and ts[a].head == b-1
                            and ts[b-1].rel == "acl:relcl")


def _part_position(tree: _Tree):
    """A full expanded participle can precede a bare noun or follow it with commas."""
    for v, t in enumerate(tree):
        if (t.rel != "acl" or t.head < 0 or t.pos != "VERB" or "VerbForm=Part" not in t.feats
                or "Variant=Short" in t.feats or tree[t.head].pos != "NOUN"):
            continue
        n = tree[t.head]
        if (_feat(t, "Case") != _feat(n, "Case") or _number(t) != _number(n)
                or _role(n) not in ("nsubj", "obj", "obl")
                or any(k.head == t.head and j != v and k.rel not in ("case", "punct")
                       for j,k in enumerate(tree))):
            continue
        ids = _subtree(tree, v)
        if not ids:
            continue
        a, b = ids[0], ids[-1]+1
        if tree[a].word == ",":
            a += 1
        if tree[b-1].word == ",":
            b -= 1
        if not 2 <= b-a <= 5 or any(
            x.pos in ("PART", "PUNCT", "CCONJ", "SCONJ") or x.rel in ("conj", "acl", "acl:relcl")
            and x is not t for x in tree[a:b]
        ):
            continue
        phrase = _text(tree, a, b)
        if a == 0:
            phrase = phrase[:1].lower()+phrase[1:]
        if b == t.head and n.word.islower():
            pause = "," if b+1 < len(tree) and tree[b+1].pos != "PUNCT" else ""
            yield _Rule(a, b+1, f"{n.word}, {phrase}{pause}", "part-after", 1.5,
                        lambda ts, x, y: any(ts[k].head == x and ts[k].rel == "acl" for k in range(x+1,y)))
        elif (a >= 2 and t.head == a-2 and tree[a-1].word == ","
              and _role(n) in ("nsubj", "obj") and n.head > b and b+1 < len(tree)
              and tree[b].word == "," and tree[b+1].pos not in ("CCONJ", "SCONJ", "PUNCT")):
            noun = n.word[:1].lower()+n.word[1:] if t.head == 0 and not n.named else n.word
            if noun.islower():
                yield _Rule(a-2, b+1, f"{phrase} {noun}", "part-before", 1.6,
                            lambda ts, x, y: any(ts[k].head == y-1 and ts[k].rel == "acl" for k in range(x,y-1)))


def _nominal_predicate(tree: _Tree):
    """Elide a present copula only in a two-NP definition.

    The reverse direction can incorrectly turn a historical job title into a
    current one. Never infer present tenure from a dash alone.
    """
    if len(tree) > 18 or tree[-1].word != ".":
        return
    heads = [i for i, t in enumerate(tree) if t.rel == "root" and t.lemma == "являться"
             and t.word in ("является", "являются") and "Tense=Pres" in t.feats]
    if len(heads) != 1:
        return
    v = heads[0]
    subjects = _children(tree, v, "nsubj")
    predicates = _children(tree, v, "obl")
    if len(subjects) != 1 or len(predicates) != 1:
        return
    a, b = subjects[0], predicates[0]
    if (not a < v < b or _feat(tree[a], "Case") != "Nom" or _feat(tree[b], "Case") != "Ins"
            or tree[a].pos not in ("NOUN", "PROPN", "PRON") or tree[b].pos != "NOUN"
            or _subtree(tree, a) != tuple(range(v)) or any(
                n.pos not in ("NOUN", "PROPN", "ADJ", "DET", "PRON") for n in tree[:v])):
        return
    result = _np(tree, b, "nomn")
    if not result or result[0] != tuple(range(v+1, len(tree)-1)):
        return

    def valid(ts, start, end):
        if (ts[a].word != tree[a].word or ts[b].pos != "NOUN"
                or any(_feat(ts[k], "Case") != "Nom" for k in (a, b))):
            return False
        return (ts[a].head == -1 and ts[b].head == a and _role(ts[b]) in ("nsubj", "appos")
                or ts[b].head == -1 and ts[a].head == b and _role(ts[a]) == "nsubj")

    yield _Rule(0, len(tree)-1, _text(tree, 0, v) + " — " + result[1], "nominal", 1.1, valid)


def _rules(tree: _Tree):
    yield from _connectives(tree)
    yield from _years(tree)
    yield from _quantities(tree)
    yield from _lower_limit(tree)
    yield from _prepositions(tree)
    yield from _voice(tree)
    yield from _relative(tree)
    yield from _coordination(tree)
    yield from _relative_location(tree)
    yield from _profession(tree)
    yield from _including(tree)
    yield from _complements(tree)
    yield from _supplements(tree)
    yield from _legal_basis(tree)
    yield from _approximate(tree)
    yield from _purpose_clause(tree)
    yield from _modified_relative(tree)
    yield from _part_position(tree)
    yield from _nominal_predicate(tree)


def construction_edits(sentence: str, language: str = "ru", *,
                       model_dir: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Return one local grammatical alternative per edit, in increasing cost."""
    if language not in ("ru", "en"):
        raise ValueError("language must be ru or en")
    if (language == "en" or not sentence or len(sentence) > 1200
            or sentence.strip() != sentence or _hazard(sentence)):
        return ()
    spans = tuple(_TOKEN.finditer(sentence))
    words = tuple(s.group() for s in spans)
    if not 3 <= len(words) <= 140 or words[-1] == "?":
        return ()
    locked = _frozen(words)
    if locked is None:
        return ()
    calendar_only = len(words) > 90
    for j, w in enumerate(words[:-1]):
        if j in locked or w not in (".", "?", "!"):
            continue
        if w != "." or not j:
            return ()
        prev, following = words[j-1], words[j+1]
        initial = len(prev) == 1 and prev.isupper() and following[0].isupper()
        abbreviation = prev in ("г", "гг", "им", "ул", "проф", "гр", "руб", "тыс")
        if not initial and not (abbreviation and not following[0].isupper()):
            return ()
        calendar_only = True
    if calendar_only and not any(re.fullmatch(r"[12][0-9]{3}(?:-м|-му|-го)?", w) for w in words):
        return ()
    location = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not location:
        raise RuntimeError("Set WASSERMARK_UDPIPE to local UDPipe 2.5 models")
    parser = _load("ru", Path(location).resolve())
    tree = parser.parse(words)
    if not tree:
        return ()
    numbers = _NUMBERS.findall(sentence)
    candidates = {}
    # Very long clauses are expensive to reparse. Keep the calendar rule
    # available while excluding wider changes of syntactic structure.
    rules = _years(tree) if calendar_only else _rules(tree)
    for rule in sorted(rules, key=lambda r: (r.cost, r.a, r.b, r.output)):
        if not 0 <= rule.a < rule.b <= len(tree) or locked.intersection(range(rule.a, rule.b)):
            continue
        edited = _replace(sentence, spans, rule)
        if (edited == sentence or edited in candidates or _NUMBERS.findall(edited) != numbers
                or _hazard(edited) or len(edited) > 1200):
            continue
        candidates[edited] = rule
        if len(candidates) == 24:
            break
    output = []
    for value, rule in candidates.items():
        new = tuple(_TOKEN.findall(value))
        size = len(_TOKEN.findall(rule.output))
        end = rule.a + size
        if len(new) != len(tree)+end-rule.b or len(new) > 140:
            continue
        parsed = parser.parse(new)
        if not parsed:
            continue
        same_heads = _anchors(tree, rule.a, rule.b) == _anchors(parsed, rule.a, end)
        stable = same_heads and _outside(tree, parsed, rule.a, rule.b, end)
        if not stable and not _local_check(tree, parsed, rule, end):
            continue
        if rule.check and not rule.check(parsed, rule.a, end):
            continue
        kind = ("construction-" if stable else "construction-local-") + rule.kind
        output.append(SyntaxEdit(value, kind, round(rule.cost + (0 if stable else 0.45), 3)))
    return tuple(sorted(output, key=lambda e: (e.cost, e.text)))
