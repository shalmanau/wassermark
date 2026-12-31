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

    def _agreement(self, e, i, j):
        """Conservative checks across the boundaries of one proposed edit."""
        kind = e.kind
        old, new = self.tokens[i:j], words(e.text)
        if not old or not new:
            return False
        before = self.tokens[max(0, i - 4):i]
        tail = _FINISH.split(self.text[e.end:e.end + 220], maxsplit=1)[0]
        after = words(tail)[:10]

        def has(w, pos):
            return any(t.POS == pos for t in self.tags(w))

        if kind == "forms-relative":
            # "written by X and illustrated by Y" needs two compatible
            # predicates. Never expand one participle without the other.
            for k, token in enumerate(after[:-1]):
                if token in {"и", "или", "либо", "но"}:
                    if any(has(v, "PRTF") for v in after[k+1:k+3]):
                        return False
        if kind == "forms-analytical" and before and len(new) > len(old):
            # A degree adverb modifying the verb would now modify the
            # auxiliary rather than the content noun.
            if has(before[-1], "ADVB"):
                return False
        if kind == "forms-repeat" and len(before) >= 2:
            # Genitive chains: 'for the repair of bridges and roads'
            # differs from 'for the repair of bridges and for roads'.
            if all(any(t.POS == "NOUN" and t.case == "gent" for t in self.tags(w))
                   for w in before[-2:]):
                return False
        if kind == "forms-additive" and after and has(after[0], "VERB"):
            # A second action on a pronoun referring to the first object
            # frequently expresses a sequence, not a list of activities.
            if any(has(w, "NPRO") for w in after[1:3]):
                return False
        if kind.startswith("flex-group"):
            # Permuting part of a series can move a separate member into
            # an alternative, even when all words have the same case.
            choices = {"или", "либо"}
            if (choices.intersection(old) and "," in self.text[e.start:e.end]) or (
                after and after[0] in choices
            ) or (before and before[-1] in choices):
                return False
            if kind.startswith("flex-group-ADJ") and after and has(after[0], "ADJF"):
                return False
        if kind == "flex-part" and self.forms[i].isupper() and len(old[0]) > 1:
            # Pymorphy does not supply reliable case information for initialisms.
            return False
        if kind == "flex-frame-subject":
            # A possessive inside a longer NP is not by itself a reason
            # to veto the whole frame. Focus on the subject and an
            # ambiguous pronoun immediately after the fronted preposition.
            if has(new[0], "NPRO") or (len(old) >= 3 and has(old[1], "NPRO")):
                return False
        if kind == "forms-period" and before and has(before[-1], "VERB"):
            if before[-1].endswith(("ся", "сь")):
                return False
        if kind == "substitute":
            def aspects(tokens):
                return {t.aspect for w in tokens for t in self.tags(w)
                        if t.POS in {"VERB", "INFN"} and t.aspect is not None}
            if len(new) != len(old):
                a, b = aspects(old), aspects(new)
                if a and b and a.isdisjoint(b):
                    return False
            # Collapsing a prepositional adverbial into a single modal
            # particle can change contrast into confirmation or certainty.
            if len(old) >= 3 and len(new) == 1 and has(old[0], "PREP") and has(new[0], "PRCL"):
                return False
            if len(new) > 1 and new[0] in {"в", "по"} and has(new[1], "NOUN"):
                # Replacing a temporal preposition with a nominal phrase
                # is unreliable for dates and modified event names.
                if after and (has(after[0], "ADJF") or has(after[0], "NPRO")):
                    if has(old[0], "PREP") and (len(old) == 1 or old[0] == "во"):
                        return False
        return True

    def _attachment(self, e, i, j):
        """Keep temporal focus, title order and dependent complements."""
        old = self.tokens[i:j]
        after = self.tokens[j : j + 4]
        before = self.tokens[max(0, i - 4) : i]
        if e.kind.startswith("flex-frame") and old:
            # Moving "for a while" behind a subject describing an event can
            # change which event lasts that long. The resolution is semantic.
            if old[0] in ("на", "за", "в", "через", "до", "после"):
                if any(w.startswith(("врем", "минут", "год", "месяц", "дн", "час")) for w in old):
                    if any(w.endswith(("тие", "ние", "ка", "ция")) for w in old):
                        return False
        if e.kind.startswith("flex-group"):
            lead = self.text[max(0, e.start - 110) : e.start]
            lead = _FINISH.split(lead)[-1]
            # Do not rearrange coordinated terms inside a capitalized title.
            if re.search(r"(?<!^)(?<!\w)[А-ЯЁ][а-яё]{3,}\s+(?:по|за|о|об|против|для|имени|в)\s+$", lead):
                return False
            if len(old) == 3 and old[1] == "и" and len(old[0]) <= 4 and len(old[2]) <= 4:
                # Short paired nouns governed by a preposition are frequently
                # fixed expressions. Even a matching parse can miss this.
                if before and any(t.POS == "PREP" for t in self.tags(before[-1])):
                    return False
            if after and after[0] in ("и", "или", "либо") and len(after) >= 3:
                # A genitive after the final noun can modify two conjuncts.
                if any(t.POS == "NOUN" and t.case == "gent" for t in self.tags(after[2])):
                    return False
        if e.kind == "forms-additive" and i and old:
            if (
                len(old) > 1 and after
                and any(t.POS == "NOUN" and t.case == "gent" for t in self.tags(before[-1]))
                and all(any(t.POS == "NOUN" and t.case == "gent" for t in self.tags(w))
                        for w in (old[-2], after[0]))
            ):
                return False
        if e.kind == "forms-repeat" and len(after) >= 2:
            if any(t.POS == "VERB" for t in self.tags(after[1])):
                return False
        if e.kind == "forms-place" and i:
            if not any(t.case in {"loct", "loc2"} for t in self.tags(before[-1])):
                return False
        if e.kind == "substitute":
            new = words(e.text)
            if new in {("только",), ("лишь",)} and after and after[0] in {"бы", "чтобы", "если", "когда"}:
                return False
            if new in {("недалеко",), ("неподалеку",)} and after and after[0] == "до":
                return False
            # Membership versus proximity is not determined by the case alone.
            if {old, new} == {("среди",), ("в", "числе")}:
                if after and any(t.animacy == "anim" for t in self.tags(after[0])):
                    return False
            if new and new[0] in ("раньше", "ранее") and "за" in before:
                return False
        return True

    def valid(self, e):
        kind = e.kind
        if kind.startswith(("flex-group", "flex-frame")) or kind in {
            "forms-relative", "forms-analytical", "forms-repeat", "forms-additive",
            "forms-period", "substitute", "flex-part",
        }:
            if not self._agreement(e, bisect_left(self.starts, e.start), bisect_left(self.starts, e.end)):
                return False
        if kind.startswith(("flex-frame", "flex-group")) or kind in {
            "forms-place", "forms-repeat", "forms-additive", "substitute",
        }:
            if not self._attachment(e, bisect_left(self.starts, e.start), bisect_left(self.starts, e.end)):
                return False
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
