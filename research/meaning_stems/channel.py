"""S139. Only change the token mapping of S134. No text-specific reader state."""

from collections import Counter
import re

import pymorphy3

from wassermark.meaning_bag import Bag
from wassermark.meaning_select import Choice, capacity
from wassermark.meaning_text import words
from wassermark.word_payload import BinaryBasis

NOUN = {"NOUN"}
ADJECTIVE = {"ADJF", "ADJS", "COMP"}
VERB = {"VERB", "INFN", "PRTF", "PRTS", "GRND"}
ADVERB = {"ADVB", "PRED"}
PARTS = {
    "content": NOUN | ADJECTIVE | VERB | ADVERB,
    "nominal": NOUN | ADJECTIVE,
    "noun": NOUN,
    "verb": VERB,
    "predicate": VERB | ADJECTIVE | ADVERB,
}
MODES = ("word", "lemma", *PARTS)
RUSSIAN = re.compile("[а-я]+")


class Morphology:
    """One local cache per run. Input tokens have already passed through words()."""

    def __init__(self):
        self.analyzer = pymorphy3.MorphAnalyzer(lang="ru")
        self.cache = {}

    def first(self, word):
        if not RUSSIAN.fullmatch(word):
            return word, None
        if word not in self.cache:
            parse = self.analyzer.parse(word)[0]
            self.cache[word] = (parse.normal_form.replace("ё", "е"), parse.tag.POS)
        return self.cache[word]

    def transform(self, seq, mode):
        if mode == "word":
            yield from seq
            return
        allowed = PARTS.get(mode)
        if allowed is None and mode != "lemma":
            raise ValueError(mode)
        for word in seq:
            token, pos = self.first(word)
            if allowed is None or pos in allowed:
                yield token


class MorphBag(Bag):
    def __init__(self, t, mode, morph):
        super().__init__(t=t)
        self.mode = mode
        self.morph = morph

    def bits(self, seq):
        return super().bits(self.morph.transform(seq, self.mode))

    def odd(self, text):
        counts = Counter(self.morph.transform(words(text), self.mode))
        return {token for token, count in counts.items() if count % 2}

    def noise(self, before, after):
        # Required bit corrections for the old pair, irrespective of any payload.
        difference = self.odd(before) ^ self.odd(after)
        flips = (self.bits(words(before)) ^ self.bits(words(after))).bit_count()
        assert flips <= len(difference) and (len(difference) - flips) % 2 == 0
        return dict(parity=len(difference), flips=flips)


def basis(changes):
    span = BinaryBasis()
    for i, change in enumerate(changes):
        span.add(change.delta, i)
    return span


def envelope(codec, source, edits):
    """Bound log2 distinct word-parity patterns before folding into 248 bits."""
    vocabulary = {}
    unique = {}
    for e in edits:
        delta = 0
        for token in codec.odd(source[e.start:e.end]) ^ codec.odd(e.text):
            delta |= 1 << vocabulary.setdefault(token, len(vocabulary))
        if delta:
            unique[e.start, e.end, delta] = Choice(e.start, e.end, delta, e.cost)
    changes = tuple(unique.values())
    paths = capacity(changes)
    rank = basis(changes).rank
    return dict(unique=len(changes), paths=round(paths, 3), rank=rank,
                ceiling=round(min(rank, paths), 3))
