"""Conservative document-local mention variants for a writer only (S99).

A name must be introduced in this document. Never consult a roster of
people, invent a missing name, edit a quotation or resolve a pronoun.
Russian morphology is optional. The blind reader does not import this code.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import re

from .meaning_text import Edit

_WORD = re.compile(r"\w+(?:\u0301\w*)*")
_RU = re.compile(r"[А-ЯЁ][а-яё]{1,39}")
_EN = re.compile(r"[A-Z][a-z]{1,39}")
_INITIAL = re.compile(r"(?:\b[A-ZА-ЯЁ]\.\s*){1,3}$")
_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Rev|Capt|Gen|Lt)\.\s*$")
_SHORT = re.compile(r"(?:[A-Z]{2,6}|[А-ЯЁ]{2,6})")
_TAIL = re.compile(
    r"(?im)^[ \t]*(?:references|sources|external links|further reading|bibliography|"
    r"примечания|ссылки|литература|список литературы|источники|библиография)[: \t]*$"
)
_PROTECTED = re.compile(
    r"(?m)^[ \t]*(?:[—–•*]|-\s|\d+[.)]\s).*|:\s*[—–].*|"
    r"(?:https?://|www\.)\S+|\S+@\S+"
)
_QUOTES = {"«": "»", "“": "”", "„": "“", "‘": "’", '"': '"', "'": "'",
           "[": "]", "{": "}", "(": ")", "<": ">", "`": "`"}


def _protected(text):
    """Mask quoted or parenthetical text and retain top-level definition spans."""
    blocked = bytearray(len(text))
    if tail := _TAIL.search(text):
        blocked[tail.start():] = b"\1" * (len(text)-tail.start())
    for m in _PROTECTED.finditer(text):
        blocked[m.start():m.end()] = b"\1" * (m.end()-m.start())
    stack, definitions = [], []
    for i, c in enumerate(text):
        if stack:
            blocked[i] = 1
        # A contraction or possessive within a word is not a quotation mark.
        if (c in "'’" and i and text[i-1].isalpha()
                and (text[i+1:i+2].isalpha() or not stack or stack[-1][0] != c)):
            continue
        if stack and c == stack[-1][0]:
            _, a, outer = stack.pop()
            if c == ")" and outer:
                definitions.append((a, i+1))
        elif (not stack and c == '"' and i and text[i-1].isalnum()
              and (i+1 == len(text) or text[i+1] in ".!?…\r\n")):
            # An orphan closing quote can occur in a scraped quotation.
            # Protect that entire paragraph, not all subsequent paragraphs.
            a = max(text.rfind('\n', 0, i), text.rfind('\r', 0, i)) + 1
            end = re.search(r'[\r\n]', text[i:])
            b = i + end.start() if end else len(text)
            blocked[a:b] = b"\1" * (b-a)
        elif c in _QUOTES:
            stack.append((_QUOTES[c], i, not stack and not blocked[i]))
            blocked[i] = 1
    return blocked, definitions


@lru_cache(maxsize=1)
def _analyzer():
    try:
        import pymorphy3
    except ImportError:
        return None
    return pymorphy3.MorphAnalyzer()


@dataclass(frozen=True)
class _Token:
    word: str
    start: int
    end: int
    sentence: int
    blocked: bool


class _Document:
    def __init__(self, text):
        self.text = text
        masked, self.definitions = _protected(text)
        self.tokens = []
        self.parse_cache = {}
        last = group = 0
        for match in _WORD.finditer(text):
            a, b = match.span()
            if re.search(r"[.!?…\n]", text[last:a]):
                group += 1
            self.tokens.append(_Token(match.group().replace("\u0301", ""), a, b, group,
                                      bool(masked[a])))
            last = b

    def parse(self, word):
        word = word.lower()
        if word not in self.parse_cache:
            self.parse_cache[word] = ()
            if re.fullmatch(r"[а-яё]{1,40}", word) and (analyzer := _analyzer()):
                self.parse_cache[word] = tuple(analyzer.parse(word))
        return self.parse_cache[word]

    def names(self, i, role):
        word = self.tokens[i].word
        if not _RU.fullmatch(word):
            return ()
        return tuple(p for p in self.parse(word) if role in p.tag and p.is_known
                     and p.tag.number == "sing" and p.tag.gender in ("masc", "femn")
                     and p.tag.case in ("nomn", "gent", "datv", "accs", "ablt", "loct"))

    def left(self, i):
        if 0 < i < len(self.tokens):
            gap = self.text[self.tokens[i-1].end:self.tokens[i].start]
            if gap.isspace() and "\n" not in gap and "\r" not in gap:
                return self.tokens[i-1].word
        return ""

    def right(self, i):
        return self.tokens[i+1].word if self.left(i+1) else ""

    def allowed(self, i, j):
        if any(t.blocked for t in self.tokens[i:j]):
            return False
        a, b = self.tokens[i].start, self.tokens[j-1].end
        if self.text[a:b] != " ".join(t.word for t in self.tokens[i:j]):
            return False
        prev = self.text[max(0, a-1):a]
        after = self.text[b:b+1]
        return not any(c in "-‐‑/\\@_\u0301" for c in prev+after)

    def edit(self, i, j, replacement, cost, kind):
        return Edit(self.tokens[i].start, self.tokens[j-1].end, replacement, cost, kind)

    def initials(self, i):
        a = self.tokens[i].start
        return _INITIAL.search(self.text[max(0, a-28):a])

    def enough_space(self, last, i, long=False):
        # Greedily space expansions even if the writer selects every variant.
        a, b = self.tokens[last], self.tokens[i]
        between = self.text[a.end:b.start]
        minimum = (95 if long else 35) if "\n" in between else (160 if long else 70)
        return b.sentence > a.sentence and i-last >= minimum

    def room_ahead(self, i, full):
        j = bisect_right(full, i)
        return j == len(full) or self.enough_space(i, full[j])


def _ru_predicate(doc, i, gender, number="sing"):
    """Require a compatible finite predicate directly or across one adverb."""
    for j in (i, i+1):
        readings = doc.parse(doc.right(j))
        for p in readings:
            if (p.tag.POS == "VERB" and p.tag.number == number
                    and p.tag.gender in (None, gender)
                    and p.tag.person in (None, "3per") and p.tag.mood != "impr"):
                return True
        if not readings or readings[0].tag.POS not in ("ADVB", "PRCL"):
            break
    return False


def _subject_context(doc, i):
    prior = doc.parse(doc.left(i))
    if not prior:
        return True
    head = prior[0]
    if head.normal_form == "год" and i >= 2 and doc.tokens[i-2].word.isdecimal():
        return True
    return head.tag.POS in ("CONJ", "ADVB", "PRCL", "INTJ")


@dataclass(frozen=True)
class _Russian:
    start: int
    end: int
    first: object
    middle: str
    last: str

    @property
    def gender(self):
        return self.first.tag.gender


def _russian_names(doc):
    """Keep only proper-name parts agreeing in number, gender and case."""
    for i, token in enumerate(doc.tokens):
        if not _RU.fullmatch(token.word) or not doc.left(i):
            continue
        surnames = doc.names(i, "Surn")
        if not surnames or doc.names(i, "Patr"):
            continue
        middle = doc.names(i-1, "Patr")
        a = i-2 if middle else i-1
        if a < 0 or (middle and not doc.left(i-1)):
            continue
        found = {}
        after = doc.parse(doc.right(i))
        for first, patronymic, last in product(doc.names(a, "Name"), middle or (None,), surnames):
            parts = (first, last) if not patronymic else (first, patronymic, last)
            if len({(p.tag.gender, p.tag.case) for p in parts}) != 1:
                continue
            # A singular nominative cannot govern this plural predicate.
            if (first.tag.case == "nomn" and after and after[0].tag.POS == "VERB"
                    and after[0].tag.number == "plur" and after[0].tag.transitivity == "tran"):
                continue
            key = first.normal_form, first.tag.gender, last.normal_form
            found[key] = _Russian(a, i+1, first, patronymic.normal_form if patronymic else "",
                                  last.normal_form)
        if len(found) == 1:
            yield next(iter(found.values()))


def _ru_given(doc, person, i, readings):
    """Restrict the syntactic role before inflecting, reject unresolved ambiguity."""
    prev = doc.left(i).lower()
    cases = {p.tag.case for p in readings if p.tag.gender == person.gender}
    if not cases:
        return None
    preposition = {
        "к": "datv", "ко": "datv", "у": "gent", "от": "gent", "для": "gent",
        "без": "gent", "о": "loct", "об": "loct", "обо": "loct", "про": "accs",
        "с": "ablt", "со": "ablt",
    }
    prior = doc.parse(prev)
    if prev in preposition:
        cases &= {preposition[prev]}
    elif (prior and prior[0].tag.POS == "VERB"
          and prior[0].tag.transitivity == "tran" and "accs" in cases):
        cases = {"accs"}
    elif "nomn" in cases and _subject_context(doc, i) and _ru_predicate(doc, i, person.gender):
        cases = {"nomn"}
    else:
        return None
    # Reject homonymous ordinary nouns or places in the selected case, e.g.
    # a winter frost with the same spelling as a Russian family name.
    for p in doc.parse(doc.tokens[i].word):
        if (p.tag.case in cases and p.tag.number == "sing"
                and p.tag.POS == "NOUN" and "Surn" not in p.tag):
            return None
    forms = set()
    for case in cases:
        p = person.first.inflect({"sing", case})
        if not p or "Name" not in p.tag or p.tag.gender != person.gender or p.tag.case != case:
            return None
        word = p.word
        if "ё" not in doc.tokens[person.start].word.lower():
            word = word.replace("ё", "е")
        forms.add(word.capitalize())
    return forms.pop() if len(forms) == 1 else None


def _russian(doc):
    names, occurrences = defaultdict(list), defaultdict(list)
    for name in _russian_names(doc):
        names[name.last].append(name)
    if not names:
        return
    for i, token in enumerate(doc.tokens):
        for surname in {p.normal_form for p in doc.names(i, "Surn")} & names.keys():
            occurrences[surname].append(i)
    for surname, people in names.items():
        # Check the whole document, including names in otherwise protected text.
        if (len({(p.first.normal_form, p.gender) for p in people}) > 1
                or len({p.middle for p in people if p.middle}) > 1):
            continue
        full = {p.end-1: p for p in people}
        full_positions = tuple(full)
        visible = [p for p in people if not doc.initials(p.start)
                   and not any(t.blocked for t in doc.tokens[p.start:p.end])]
        if not visible:
            continue
        anchor = visible[0]
        initials = doc.tokens[anchor.start].word[0]
        if anchor.middle:
            initials += doc.tokens[anchor.start+1].word[0]

        def conflict(i):
            marks = doc.initials(i)
            if not marks:
                return False
            observed = "".join(c for c in marks.group() if c.isupper())
            n = min(len(initials), len(observed))
            return observed[:n] != initials[:n]

        if any((doc.right(i) and doc.names(i+1, "Name"))
               or (i not in full and doc.left(i) and
                   (doc.names(i-1, "Name") or doc.names(i-1, "Patr")))
               or conflict(i)
               for i in occurrences[surname]):
            continue
        last = anchor.end-1
        saw_middle = bool(anchor.middle)
        for i in occurrences[surname]:
            if i < anchor.end:
                continue
            word = doc.tokens[i].word
            if i in full:
                hit = full[i]
                last = i
                if hit.middle and not saw_middle:
                    saw_middle = True
                    continue
                if (not doc.allowed(hit.start, hit.end) or doc.initials(hit.start)
                        or doc.right(i).istitle()):
                    continue
                yield doc.edit(hit.start, hit.end, word, 1.5, "mention_short")
                if hit.middle:
                    pair = doc.tokens[hit.start].word + " " + word
                    yield doc.edit(hit.start, hit.end, pair, 1.4, "mention_short")
                continue
            if (not doc.allowed(i, i+1) or doc.initials(i) or not doc.enough_space(last, i)
                    or not doc.room_ahead(i, full_positions)
                    or doc.right(i).istitle()):
                continue
            readings = doc.names(i, "Surn")
            if {r.normal_form for r in readings} != {surname}:
                continue
            if given := _ru_given(doc, anchor, i, readings):
                yield doc.edit(i, i+1, given + " " + word, 2.2, "mention_long")
                last = i


def _biographical(doc, j):
    """Strong English introduction, not an arbitrary sequence of capital letters."""
    tail = doc.text[doc.tokens[j].end:doc.tokens[j].end+220]
    birthday = re.match(r"\s+(?:was|is) born\b", tail)
    parens = re.match(r"\s*\(([^()]{4,190})\)", tail)
    if birthday:
        return True
    if not parens:
        return False
    label = parens[1]
    if re.search(r"\bborn\b[^()]*\b[12]\d{3}\b", label, re.I):
        return True
    # A range of years also occurs next to organisations and historical events.
    # Look for a personal context, without editing or resolving any pronouns.
    lead = doc.text[doc.tokens[j].end:doc.tokens[j].end+900]
    return bool(re.search(r"\b[12]\d{3}\s*[–−—-].*\b[12]\d{3}\b", label)
                and re.search(r"\b(?:he|she|his|her|him)\b", lead, re.I))


def _en_predicate(doc, i):
    return bool(re.fullmatch(
        r"is|was|has|had|does|did|will|would|could|can|may|might|[a-z]{3,}ed",
        doc.right(i)))


def _english(doc):
    tokens = doc.tokens
    seen = set()
    for start, t in enumerate(tokens):
        if (not _EN.fullmatch(t.word) or doc.left(start) or doc.initials(start)
                or t.word in {"The", "Mr", "Ms", "Mrs", "Dr", "Sir", "Lord", "Lady"}):
            continue
        j = start
        while j-start < 3 and _EN.fullmatch(doc.right(j)):
            j += 1
        if (j-start not in (1, 2) or not doc.allowed(start, j+1)
                or tokens[j].word in seen or not _biographical(doc, j)):
            continue
        surname = tokens[j].word
        seen.add(surname)
        parts = tuple(q.word for q in tokens[start:j+1])
        full = " ".join(parts)
        mentions, ambiguous = {}, False
        for i, word in enumerate(tokens):
            if word.word == surname.lower():
                ambiguous = True
            if word.word != surname:
                continue
            initial = doc.initials(i)
            if initial:
                ambiguous |= initial.group()[0] != parts[0][0]
                continue
            a = i
            while a and _EN.fullmatch(doc.left(a)):
                a -= 1
            prev = tuple(q.word for q in tokens[a:i])
            if prev and prev not in (parts[:-1], parts[:1]):
                # Sentence-initial connectors can precede a subject. Other
                # capitalised neighbours could be a different given name.
                if len(prev) != 1 or prev[0].lower() not in {
                    "when", "after", "before", "while", "as", "although", "if", "but",
                    "and", "since", "for", "in", "on", "with", "by", "to", "of",
                }:
                    ambiguous = True
                a = i
            mentions[i] = a
        if ambiguous:
            continue
        last = j
        full_positions = tuple(i for i, a in mentions.items() if a < i)
        expanded_triple = False
        for i, a in mentions.items():
            before = doc.text[max(0, tokens[a].start-20):tokens[a].start]
            if (i <= j or not doc.allowed(a, i+1) or doc.right(i).istitle() or _TITLE.search(before)
                    or doc.initials(a)
                    or doc.left(a).lower() in {"the", "a", "an"}
                    or doc.text[tokens[i].end:tokens[i].end+1] in ("'", "’")):
                continue
            if a < i:
                last = i
                yield doc.edit(a, i+1, surname, 1.5, "mention_short")
            elif (not expanded_triple and doc.enough_space(last, i, long=len(parts) == 3)
                  and doc.room_ahead(i, full_positions)
                  and _en_predicate(doc, i)):
                # A three-part restatement is too formal mid-paragraph.
                if len(parts) == 3:
                    prefix = doc.text[doc.text.rfind("\n", 0, tokens[i].start)+1:tokens[i].start]
                    if len(prefix.strip()) > 18:
                        continue
                yield doc.edit(i, i+1, full, 2.2, "mention_long")
                last = i
                expanded_triple = len(parts) == 3


def _agreement(doc, phrase):
    """Get one unambiguous nominative noun head after any agreeing adjectives."""
    modifiers = []
    for w in phrase:
        readings = [p for p in doc.parse(w) if p.is_known and p.tag.case == "nomn"]
        nouns = {(p.tag.gender, p.tag.number) for p in readings
                 if p.tag.POS == "NOUN" and p.tag.animacy == "inan"}
        if nouns:
            compatible = {(g, n) for g, n in nouns if all(
                any(p.tag.number == n and p.tag.gender in (g, None) for p in adj)
                for adj in modifiers)}
            return compatible.pop() if len(compatible) == 1 else None
        adjectives = [p for p in readings if p.tag.POS in ("ADJF", "PRTF")]
        if not adjectives:
            break
        modifiers.append(adjectives)
    return None


def _matches(short, phrase):
    if not 2 <= len(phrase) <= 8:
        return False
    if short.isascii():
        if not all(_EN.fullmatch(w) or w in ("the", "of", "for", "and") for w in phrase):
            return False
        return (phrase[0].istitle() and phrase[-1].istitle()
                and "".join(w[0] for w in phrase if w.istitle()) == short)
    return (phrase[0].istitle() and all(re.fullmatch(r"[А-ЯЁа-яё]{2,40}", w) for w in phrase)
            and "".join(w[0].upper() for w in phrase) == short)


def _definitions(doc):
    positions = [t.start for t in doc.tokens]
    for a, b in doc.definitions:
        left = bisect_left(positions, a)
        right = bisect_left(positions, b)
        if not left or not doc.text[doc.tokens[left-1].end:a].isspace():
            continue
        inside = doc.text[a+1:b-1]
        if _SHORT.fullmatch(inside):
            for i in range(max(0, left-8), left-1):
                phrase = tuple(t.word for t in doc.tokens[i:left])
                if doc.allowed(i, left) and _matches(inside, phrase):
                    yield inside, phrase, i, right
        elif _SHORT.fullmatch(doc.tokens[left-1].word) and doc.allowed(left-1, left):
            phrase = tuple(inside.split(" "))
            if _matches(doc.tokens[left-1].word, phrase):
                yield doc.tokens[left-1].word, phrase, left-1, right


def _abbreviations(doc):
    entries = defaultdict(list)
    for short, phrase, i, j in _definitions(doc):
        entries[short].append((phrase, i, j))
    tokens = doc.tokens
    for short, declarations in entries.items():
        # A second definition is itself reason to decline, even if it looks similar.
        if len(declarations) != 1 or doc.text.count("(" + short + ")") > 1:
            continue
        phrase, anchor, after = declarations[0]
        english = short.isascii()
        article = doc.left(anchor).lower() == "the"
        if english:
            # Distinguish an organisation from initials of a personal name.
            if not article and not any(w.islower() for w in phrase):
                continue
        elif not (agreement := _agreement(doc, phrase)):
            continue
        evidence = {doc.left(i).lower() == "the" for i in range(after, len(tokens))
                    if tokens[i].word == short and doc.allowed(i, i+1)}
        if not evidence:
            continue
        last = after-1
        for i in range(after, len(tokens)):
            if tokens[i].word == short:
                stop = i+1
                if not doc.enough_space(last, i, long=True):
                    continue
                replacement = " ".join(phrase)
                if english and doc.left(i).lower() != "the":
                    if not article:
                        continue
                    beginning = i == 0 or tokens[i-1].sentence != tokens[i].sentence
                    replacement = ("The " if beginning else "the ") + replacement
                cost = 2.8
            elif (tokens[i].word == phrase[0]
                  and tuple(t.word for t in tokens[i:i+len(phrase)]) == phrase):
                stop = i+len(phrase)
                if english and (doc.left(i).lower() == "the") not in evidence:
                    continue
                replacement, cost = short, 1.7
            else:
                continue
            if (not doc.allowed(i, stop) or doc.initials(i)
                    or doc.left(i).istitle() and doc.left(i) != "The"):
                continue
            if english:
                if not _en_predicate(doc, stop-1):
                    continue
            elif not _subject_context(doc, i) or not _ru_predicate(doc, stop-1, *agreement):
                continue
            yield doc.edit(i, stop, replacement, cost, "mention_org")
            last = stop-1


def mention_edits(text: str) -> tuple[Edit, ...]:
    """Return optional variants in original Python string offsets, never mutate text."""
    doc = _Document(text)
    variants = {*_russian(doc), *_english(doc), *_abbreviations(doc)}
    return tuple(sorted(variants, key=lambda x: (x.start, x.end, x.cost, x.text, x.kind)))
