"""Russian lexical graph and inflection without a neural runtime dependency."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

from .meaning_text import Edit, WORD_RE

KEEP = {"ADJF", "ADVB", "VERB", "INFN", "ADJS", "NOUN", "GRND", "PRTF", "PRTS", "COMP"}
PROTECT = frozenset(
    "Name Surn Patr Geox Orgn UNKN Erro Abbr Init Slng Infr Arch Trad Prdx Apro Anum Poss Ques Dmns Prnt Coll V-be Af-p".split()
)
RUS = re.compile(r"[а-яё]{3,}")


def norm(word):
    return word.casefold().replace("ё", "е")


WORD = re.compile(r"[а-яё]{3,}", re.I)


class Graph:
    def __init__(self, path):
        import pymorphy3

        self.m = pymorphy3.MorphAnalyzer()
        self.graph = defaultdict(list)
        for row in json.loads(Path(path).read_bytes()):
            x, y = row["a"], row["b"]
            self.graph[x].append((y, row))
            self.graph[y].append((x, row))
        self.parse = lru_cache(maxsize=24000)(self.m.parse)

    def form(self, tag, base):
        features = ("case", "number", "gender", "tense", "person", "mood")
        req = {getattr(tag, k) for k in features if getattr(tag, k) is not None}
        if tag.case == "accs" and tag.animacy:
            req.add(tag.animacy)
        for other in self.parse(base):
            if (
                norm(other.normal_form) != base
                or other.tag.grammemes & PROTECT
                or other.tag.POS
                != {
                    "VERB": "INFN",
                    "ADJS": "ADJF",
                    "PRTF": "INFN",
                    "PRTS": "INFN",
                    "GRND": "INFN",
                }.get(tag.POS, tag.POS)
            ):
                continue
            if (
                other.tag.aspect != tag.aspect
                or tag.transitivity
                and tag.transitivity != other.tag.transitivity
            ):
                continue
            if tag.POS == "NOUN" and (
                tag.gender != other.tag.gender or tag.animacy != other.tag.animacy
            ):
                continue
            if tag.POS in ("GRND", "PRTF", "PRTS", "ADJS"):
                req.add(tag.POS)
            q = other.inflect(req) if req else other
            if (
                q
                and q.tag.POS == tag.POS
                and all(getattr(tag, k) == getattr(q.tag, k) for k in features)
            ):
                return q.word
        return None

    def edits(self, s, limit=5):
        allowed = True
        barriers = re.compile(r'[«»“”"\[\]()]')
        offset = 0
        for match in WORD_RE.finditer(s):
            w = match.group()
            for b in barriers.findall(s[offset : match.start()]):
                allowed = b in "»”)]" or (b == '"' and not allowed)
            offset = match.end()
            if (
                not allowed
                or not WORD.fullmatch(w)
                or w[:1].isupper()
                and match.start()
                or w.isupper()
                or any(
                    c in "-" + "‐–"
                    for c in s[max(0, match.start() - 1) : match.start()]
                    + s[match.end() : match.end() + 1]
                )
            ):
                continue
            x = self.parse(norm(w))[0]
            key = norm(x.normal_form)
            if (
                x.tag.POS not in KEEP
                or x.tag.grammemes & PROTECT
                or x.score < 0.36
                or x.tag.animacy == "anim"
                or x.tag.POS in ("COMP", "GRND", "PRTS", "PRTF")
                or x.tag.POS == "NOUN"
                and len(w) < 5
            ):
                continue
            options = []
            for alt, r in self.graph.get(key, ()):
                if alt.startswith("не") != key.startswith("не"):
                    continue
                if key.endswith(("ся", "сь")) != alt.endswith(("ся", "сь")):
                    continue
                y = self.form(x.tag, alt)
                if (
                    not y
                    or not self.m.word_is_known(y)
                    or norm(y) == norm(w)
                    or min(len(y), len(w)) < 3
                ):
                    continue
                conf = (
                    r["shared"]
                    + r["syn"] * 0.45
                    + min(1, r["n"] / 30) * 0.5
                    + r["q"]
                    + r["high"] / r["n"] * 0.6
                )
                if w[0].isupper():
                    y = y.capitalize()
                options.append((Edit(match.start(), match.end(), y, 5 - conf * 0.8, "lex"), r))
            yield from sorted(options, key=lambda z: z[0].cost)[:limit]
