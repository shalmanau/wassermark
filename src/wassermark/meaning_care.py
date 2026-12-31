"""Cross-check candidate grammar and protect repeated chronological structures.

These checks are computed solely from the cover. The reader needs neither
the analyses below nor the proposal machinery. No persistent document cache.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from functools import lru_cache

from .meaning_text import WORD_RE, words

_CASES = {
    "в": {"accs", "loct", "loc2"},
    "во": {"accs", "loct", "loc2"},
    "на": {"accs", "loct", "loc2"},
    "к": {"datv"},
    "ко": {"datv"},
    "о": {"loct"},
    "об": {"loct"},
    "с": {"gent", "ablt"},
    "со": {"gent", "ablt"},
    "по": {"datv", "loct"},
    "при": {"loct"},
    "за": {"accs", "ablt"},
    "под": {"accs", "ablt"},
    "над": {"ablt"},
    **{p: {"gent"} for p in ("из", "для", "после", "от", "у")},
}
_DAY = re.compile(
    r"(?:^|[.!?\n])\s*(\d{1,2})\s+(?:января|февраля|марта|апреля|мая|июня|июля|"
    r"августа|сентября|октября|ноября|декабря)\b",
    re.I,
)
_FINISH = re.compile(r"[.!?…\n]")
_LOCATIVE = {"которой": "femn", "котором": "masc", "которых": "plur"}


class Care:
    def __init__(self, text):
        self.text = text
        self.days = {m.start(1) for m in _DAY.finditer(text)}
        self.starts = [m.start() for m in WORD_RE.finditer(text)]
        self.forms = WORD_RE.findall(text)
        self.tokens = words(text)
        from .meaning_syntax import _morphology

        try:
            morph = _morphology()
        except (RuntimeError, ImportError):
            morph = None

        @lru_cache(maxsize=1024)
        def tags(word):
            if morph is None:
                return ()
            return tuple(m.tag for m in morph.parse(word) if m.is_known)

        self.tags = tags

    def _locative(self, index, ending):
        # The parser can assign a plausible feminine gender to unknown
        # place names and even to a masculine noun with a soft ending.
        if index < 1 or not self.forms[index - 1].islower():
            return False
        candidates = set()
        for tag in self.tags(self.tokens[index - 1]):
            if tag.POS != "NOUN" or tag.case not in {"loct", "loc2", "accs"}:
                continue
            if tag.number == "plur":
                candidates.add("plur")
            elif tag.gender in ("masc", "neut"):
                candidates.add("masc")
            elif tag.gender == "femn":
                candidates.add("femn")
        return candidates == {_LOCATIVE.get(ending)}

    def _repeat(self, index, prep):
        if index >= len(self.tokens) or prep not in _CASES:
            return False
        choices = self.tags(self.tokens[index])
        return any(
            t.POS in {"NOUN", "ADJF", "PRTF", "NPRO"} and t.case in _CASES[prep] for t in choices
        )

    def valid(self, e):
        kind = e.kind
        if (
            kind.startswith(("flex-", "structure-"))
            and e.start in self.days
            and len(self.days) >= 4
        ):
            # Several consecutive date-first lines form a chronology. Retain
            # their ordering cue even though single sentences allow movement.
            return False
        if kind == "flex-part":
            # "the outbreak of disease, which began ..." must not become
            # "the outbreak of [which began ...] disease". Preserve a noun
            # followed directly by its possible genitive complement.
            j = bisect_left(self.starts, e.start)
            if 0 < j < len(self.starts):
                gap = self.text[self.starts[j - 1] + len(self.forms[j - 1]) : e.start]
                if (
                    gap.isspace()
                    and any(t.POS == "NOUN" for t in self.tags(self.tokens[j - 1]))
                    and any(t.POS == "NOUN" and t.case == "gent" for t in self.tags(self.tokens[j]))
                ):
                    return False
        if kind.endswith("part-after"):
            # Never insert a parenthesis between a head and a capitalized
            # apposition. The last retained token belongs to the right side.
            tail = e.text.rsplit(",", 1)[-1].strip()
            if tail[:1].isupper():
                return False
            if e.text.count(",") >= 2:
                # The promoted modifier must not split a noun from its
                # dependent preposition or genitive complement.
                if not any(t.POS == "VERB" for t in self.tags(tail)):
                    return False
            elif any(
                any(t.POS == "PREP" for t in self.tags(w))
                for w in words(tail)[1:]
            ):
                # A preposition formerly attached to the head noun could
                # be reassigned to the participle.
                return False
        if kind == "forms-participle":
            # A second finite verb may still require the relative pronoun
            # as subject. Stay conservative if a finite clause follows.
            tail = _FINISH.split(self.text[e.end : e.end + 400], maxsplit=1)[0]
            if any(any(t.POS == "VERB" for t in self.tags(w)) for w in words(tail)):
                return False
        if kind not in {
            "forms-place",
            "forms-repeat",
            "forms-degree-bound",
            "substitute",
            "forms-later",
            "dense-reference",
        }:
            return True
        i = bisect_left(self.starts, e.start)
        j = bisect_left(self.starts, e.end)
        after = self.tokens[j] if j < len(self.tokens) else ""
        new = words(e.text)
        if kind == "forms-place":
            return bool(new) and self._locative(i, new[-1])
        if kind == "forms-repeat":
            return bool(new) and self._repeat(j, new[-1])
        if kind == "forms-degree-bound":
            # Avoid colloquial comparative forms under oblique government.
            return not any(
                x in ("протяжении", "течение", "составе", "период", "всего", "размере")
                for x in self.tokens[max(0, i - 2) : i]
            )
        if kind == "substitute":
            old = self.tokens[i:j]
            if old in {("вновь",), ("снова",)} and any(
                t.POS in ("PRTF", "ADJF", "PRTS") for t in self.tags(after)
            ):
                return False
            if new == ("однако",) and "хотя" in self.tokens[max(0, i - 18) : i]:
                return False
        return True
