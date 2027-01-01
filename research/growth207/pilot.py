"""Generate candidate slots with a shared lexical or grammatical anchor."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re

from wassermark.meaning_constructions import _feat
from wassermark.meaning_editor import sentences
from wassermark.meaning_syntax import _load, _TOKEN
from wassermark.meaning_text import Edit

from .fit import MOBILE


@dataclass(frozen=True)
class Slot:
    start: int
    end: int
    output: str
    group: str
    common: int
    left: tuple[int, int]
    right: tuple[int, int]

    @property
    def support(self):
        return max(min(self.left), min(self.right))


def anchors(word):
    if word.isdecimal():
        return ("<year>" if len(word) == 4 and word[0] in "12" else "<num>",)
    if word.islower() or len(word) == 1:
        return (word,)
    return (word, word.lower())


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def support(table, a, b, side, anchor):
    return tuple(
        sum(table[term][side].get(key, 0) for key in anchors(anchor)) for term in (a, b)
    )


def direct(t, w, model):
    table = model["slots"]
    for i, orig in enumerate(w):
        if i and not t[i].word.islower():
            continue
        for j in range(i + 1, min(i + 4, len(t))):
            a = " ".join(w[i:j])
            if any(not x.word.islower() for x in t[i + 1 : j]):
                continue
            for group, b, n in model["edges"].get(a, ()):
                if not b:
                    continue
                left = support(table, a, b, 0, t[i - 1].word if i else ".")
                right = support(table, a, b, 1, t[j].word)
                if max(min(left), min(right)):
                    yield Slot(i, j, b, group, n, left, right)


def movable(t, w, model):
    table = model["slots"]
    for group, forms in MOBILE.items():
        start_words = {v.split()[0] for v in forms}
        for i, orig in enumerate(w):
            if orig not in start_words:
                continue
            j = i + (2 if group == "prep" else 1)
            if j >= len(t):
                continue
            name = " ".join(w[i:j])
            if name not in table or name not in forms:
                continue
            head = t[j - 1]
            v = head.head
            if v < 0 or v not in (i - 1, j):
                continue
            if t[v].pos not in ("VERB", "AUX") or t[v].word != w[v]:
                continue
            if group == "adv":
                if head.rel != "advmod" or head.pos != "ADV":
                    continue
            elif head.pos != "PRON" or head.rel not in ("iobj", "obj", "obl"):
                continue
            elif group == "prep" and t[i].head != j - 1:
                continue
            elif group in ("acc", "dat") and _feat(head, "Case") != group.title():
                continue
            verb = w[v]
            exact = tuple(table[name][k].get(verb, 0) for k in (0, 1))
            same = tuple(
                sum(table[f][k].get(verb, 0) for f in forms) for k in (0, 1)
            ) if group in ("acc", "dat") else exact
            if not min(same):
                continue
            prefix = " ".join((name, verb)) if v < i else " ".join((verb, name))
            yield Slot(
                min(i, v), max(j, v + 1), prefix, "mobile-" + group,
                model["mobile"][name], exact, same,
            )


def passive(t, w, model):
    for i, x in enumerate(t):
        if x.pos != "VERB" or "Variant=Short" not in x.feats or "Voice=Pass" not in x.feats:
            continue
        if "Aspect=Perf" not in x.feats or i == 0:
            continue
        aux = (
            "были" if _feat(x, "Number") == "Plur"
            else {"Masc": "был", "Fem": "была", "Neut": "было"}.get(_feat(x, "Gender"))
        )
        if not aux:
            continue
        n = next(
            (v for _, dest, v in model["edges"].get("", ()) if dest == aux), 0
        )
        counts = model["slots"][aux][1].get(w[i], 0)
        if not n or not counts:
            continue
        attached = [u for u, y in enumerate(t) if y.head == i and y.rel in ("aux:pass", "aux", "cop")]
        evidence = (counts, n)
        if attached == [i - 1] and w[i - 1] == aux:
            yield Slot(i - 1, i + 1, w[i], "drop-aux", n, evidence, evidence)
        if not attached and t[i - 1].pos not in ("VERB", "AUX", "PUNCT"):
            yield Slot(i, i + 1, aux + " " + w[i], "add-aux", n, evidence, evidence)


def optional(t, w, model):
    for i, x in enumerate(t):
        if x.word.lower() != "с" or i + 3 >= len(t):
            continue
        if not (w[i + 1].isdecimal() and w[i + 2] == "по" and w[i + 3].isdecimal()):
            continue
        if len(w[i + 1]) != 4 or len(w[i + 3]) != 4 or w[i + 1] >= w[i + 3]:
            continue
        phrase = "в период"
        n = model["optional"][phrase]
        counts = model["slots"][phrase][1].get("с", 0)
        if not n or not counts:
            continue
        evidence = (counts, n)
        if i >= 2 and w[i - 2 : i] == ("в", "период"):
            yield Slot(i - 2, i + 1, "с", "range", n, evidence, evidence)
        else:
            yield Slot(i, i + 1, "в период с", "range", n, evidence, evidence)


def candidates(t, model):
    w = tuple(x.word.lower() for x in t)
    for generator in (direct, movable, passive, optional):
        for slot in generator(t, w, model):
            yield slot


def sources(text, folder, parser=None):
    if parser is None:
        parser = _load("ru", (Path(folder) / "parser").resolve())
    for offset, s in sentences(text):
        if not 12 <= len(s) <= 740 or not s.endswith((".", "!", "?")):
            continue
        if re.search(r"[<>@\\_\t\r\n]|^[-—–]", s):
            continue
        matches = tuple(_TOKEN.finditer(s))
        if not 4 <= len(matches) <= 100:
            continue
        t = parser.parse(tuple(m[0] for m in matches))
        if t:
            yield (offset, s, matches, t)


def emit(text, offset, matches, slot, cost=1.2):
    i, j = slot.start, slot.end
    a = matches[i].start() + offset
    b = matches[j - 1].end() + offset
    value = slot.output
    if not i and text[a].isupper():
        value = value[0].upper() + value[1:]
    return Edit(a, b, value, cost, "growth-" + slot.group)
