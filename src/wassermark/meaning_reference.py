"""Conservative document-local Russian naming variants."""

from collections import Counter, defaultdict
from pathlib import Path
import re

from .meaning_constructions import _feat
from .meaning_editor import sentences
from .meaning_mentions import _protected
from .meaning_syntax import _load, _morphology, _TOKEN
from .meaning_text import Edit

_NAME = re.compile(r"[А-ЯЁ][а-яё]{2,36}")
_BRAND = re.compile(r"[A-Z][A-Za-z]{2,28}")


def _pairs(t, morph):
    for i, (x, y) in enumerate(zip(t, t[1:])):
        if not (
            x.pos in ("NOUN", "PROPN")
            and y.pos in ("PROPN", "NOUN", "X", "ADJ")
            and (x.head == i + 1 or y.head == i)
            and not (i and t[i - 1].word[0].isupper() and _NAME.fullmatch(t[i - 1].word))
        ):
            continue
        if i + 2 < len(t) and t[i + 2].word[0].isupper():
            continue
        if (
            _NAME.fullmatch(x.word)
            and _NAME.fullmatch(y.word)
            and (
                any("Name" in p.tag and "nomn" in p.tag for p in morph.parse(x.word))
                or x.pos == "PROPN"
                and y.pos == "PROPN"
                and y.rel == "flat:name"
            )
            and _feat(x, "Case") == "Nom"
            and not any("Patr" in p.tag for p in morph.parse(y.word))
        ):
            yield i, x.word, y.word, "personal"
        elif (
            x.word.lower() == x.lemma
            and _feat(x, "Case") == "Nom"
            and _BRAND.fullmatch(y.word)
            and x.pos == "NOUN"
            and y.head == i
            and y.rel == "appos"
            and x.rel.startswith("nsubj")
        ):
            yield i, x.word.lower(), y.word, "group"


def _covered(t, i, j):
    return (
        (
            i > 0
            and (
                t[i - 1].pos in ("ADJ", "DET", "NUM", "PROPN", "ADP")
                or t[i - 1].rel in ("nmod", "appos", "amod", "flat:name")
            )
        )
        or (j < len(t) and t[j].word[0].isupper())
        or any(
            n.head in range(i, j)
            and k not in range(i, j)
            and n.rel
            in ("amod", "det", "appos", "nummod", "conj", "nmod", "flat:name", "flat:foreign")
            for k, n in enumerate(t)
        )
    )


def _edits(text, folder):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    morph = _morphology()
    blocked, _ = _protected(text)
    groups = defaultdict(list)
    singles = defaultdict(list)
    for start, s in sentences(text):
        if not 12 <= len(s) <= 740 or not s.endswith((".", "!", "?")):
            continue
        toks = list(_TOKEN.finditer(s))
        if not 4 <= len(toks) <= 96:
            continue
        t = parser.parse(tuple(m.group() for m in toks))
        if not t:
            continue
        for i, x, y, kind in _pairs(t, morph):
            a, b = start + toks[i].start(), start + toks[i + 1].end()
            if not any(blocked[a:b]) and text[a:b].lower() == (x + " " + y).lower():
                groups[x, y, kind].append(
                    (
                        a,
                        b,
                        not _covered(t, i, i + 2)
                        and any(n.rel.startswith("nsubj") for n in t[i : i + 2]),
                    )
                )
        for i, n in enumerate(t):
            if (
                n.rel.startswith("nsubj")
                and (_NAME.fullmatch(n.word) or _BRAND.fullmatch(n.word))
                and n.head > i
                and not _covered(t, i, i + 1)
            ):
                a, b = start + toks[i].start(), start + toks[i].end()
                if not any(blocked[a:b]):
                    singles[n.word].append((a, b, i == 0))
    counts = Counter(k for (x, y, _), rows in groups.items() if len(rows) >= 2 for k in (x, y))
    for (x, y, kind), spans in groups.items():
        if counts[x] != 1 or counts[y] != 1 or len(spans) < 2 or len(singles[y]) < 2:
            continue
        for a, b, ok in spans[1:]:
            if ok and any(a - u >= 80 for u, _, _ in singles[y]):
                yield Edit(a, b, y, 1.08, "reference-" + kind + "-short")
        last = spans[0][1]
        for a, b, first in singles[y]:
            if a - last < 325 or any(abs(u - a) < 120 for u, _, _ in spans):
                continue
            if re.search(r"\b" + re.escape(x) + r"\b", text[max(0, a - 120) : a], re.I):
                continue
            last = a
            yield Edit(
                a,
                b,
                (x.capitalize() if first else x) + " " + y,
                1.48,
                "reference-" + kind + "-full",
            )


def edits(text, folder):
    return list(_edits(text, folder))
