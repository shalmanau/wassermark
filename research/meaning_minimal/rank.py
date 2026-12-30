"""S133. A message-independent cost for edits from a frozen proposal bank."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path
import re

from wassermark.meaning_syntax import _load
from wassermark.meaning_text import END_RE, Edit, _pieces, _word

# Use the reader's word boundaries. Supply punctuation separately to UDPipe.
_TOKEN = re.compile(r"[^\W_]+|\S")
_FUNCTION = {"ADP", "CCONJ", "SCONJ", "AUX", "PART", "DET", "PRON"}
_SCOPE = {"ADV", "PART", "AUX", "NUM", "DET", "PRON"}
_LEXICAL = {
    "PROPN": 14, "NUM": 11, "PART": 6, "AUX": 4, "PRON": 4, "ADV": 3.5,
    "DET": 3, "VERB": 3, "NOUN": 3, "ADJ": 2.8, "SCONJ": 2,
    "CCONJ": 1.4, "ADP": 1.4,
}
_MORPH = {
    "Polarity": 9, "Mood": 5, "Tense": 3, "Aspect": 2, "Voice": 1.5,
    "Person": 3, "Number": 2, "Degree": 4, "Case": 1, "VerbForm": 1.5,
    "NumType": 3, "PronType": 2,
}


def _lemma(node):
    return _word(node.lemma if node.lemma and node.lemma != "_" else node.word)


def _feats(node):
    return dict(item.split("=", 1) for item in node.feats.split("|") if "=" in item)


def _lexical(node):
    if any(ch.isdigit() for ch in node.word):
        return 20
    return _LEXICAL.get(node.pos, 3)


def _align(old, new, spans):
    """Anchor unchanged context, then align inside each span separately.

    Keeping equal words aligned across a permutation lets us measure order
    and dependency changes without also charging for lexical substitutions.
    """
    pairs = {-1: -1}  # UD root
    i = j = 0
    for a, b, c, d in spans:
        pairs.update(zip(range(i, a), range(j, c), strict=True))
        left = [k for k in range(a, b) if old[k].word[0].isalnum()]
        right = [k for k in range(c, d) if new[k].word[0].isalnum()]
        for key in (lambda n: _word(n.word), _lemma, lambda n: n.pos):
            for x in left.copy():
                y = next((y for y in right if key(old[x]) == key(new[y])), None)
                if y is not None:
                    left.remove(x)
                    right.remove(y)
                    pairs[x] = y
        i, j = b, d
    pairs.update(zip(range(i, len(old)), range(j, len(new)), strict=True))
    return pairs


@dataclass(frozen=True)
class Word:
    lemma: str
    pos: str
    origin: int | None
    initial: bool


@dataclass(frozen=True)
class Change:
    words: tuple[Word, ...]
    lexical: float = 0
    grammar: float = 0
    order: float = 0
    size: float = 0

    @property
    def cost(self):
        return self.lexical + self.grammar + self.order + self.size


def _change(old, new, spans, offset):
    pairs = _align(old, new, spans)
    before = [i for i, n in enumerate(old) if n.word[0].isalnum()]
    after = [j for j, n in enumerate(new) if n.word[0].isalnum()]
    origins = {j: offset + k for k, i in enumerate(before) if (j := pairs.get(i)) is not None}
    words = tuple(Word(_lemma(new[j]), new[j].pos, origins.get(j), k == 0)
                  for k, j in enumerate(after))
    if not spans:
        return Change(words)

    lexical = grammar = order = 0.0
    for i in before:
        n = old[i]
        if i not in pairs:
            lexical += 1.25 * _lexical(n)
            continue
        j = pairs[i]
        m = new[j]
        unchanged = _word(n.word) == _word(m.word)
        if _lemma(n) != _lemma(m):
            # A different parse of an unmodified surface form is weak evidence.
            lexical += .25 if unchanged else max(_lexical(n), _lexical(m))
            if not unchanged and any(t.head == i and t.rel == "xcomp" for t in old):
                lexical += 3
        elif not unchanged:
            lexical += .3
        if n.pos != m.pos:
            grammar += .4 if unchanged else 1.3
        if n.feats != m.feats:
            a, b = _feats(n), _feats(m)
            grammar += (.2 if unchanged else 1) * sum(
                w for feature, w in _MORPH.items() if a.get(feature) != b.get(feature))
        # Head *identity* is compared after alignment, never by absolute index.
        if pairs.get(n.head) != m.head or n.rel != m.rel:
            grammar += 2.3 if n.pos in _SCOPE or n.rel in {"nsubj", "obj", "iobj", "case"} else 1.1
        elif n.head != -1 and (n.head < i) != (m.head < j):
            order += 1.5 if n.pos in _SCOPE else .7
    lexical += sum(1.25 * _lexical(new[j]) for j in after if j not in origins)

    # Count inversions only among mapped words inside the same replacement.
    for a, b, _, _ in spans:
        for i, k in combinations((i for i in range(a, b) if i in pairs), 2):
            if pairs[i] > pairs[k]:
                order += .85 if {old[i].pos, old[k].pos} & _SCOPE else .35
    for i, j in ((before[0], after[0]), (before[-1], after[-1])):
        if pairs.get(i) != j:
            order += 2.0

    def breadth(tree):
        return sum(abs(k - t.head) for k, t in enumerate(tree)
                   if t.head != -1 and t.word[0].isalnum())

    def punctuation(tree):
        return tuple(t.word for t in tree if not t.word[0].isalnum())

    length = sum(len(n.word) for n in new) - sum(len(n.word) for n in old)
    size = (.07 * abs(length) + .09 * max(length, 0) +
            .45 * abs(len(after) - len(before)) + .7 * max(0, len(after) - len(before)) +
            .85 * (punctuation(old) != punctuation(new)) +
            .1 * min(25, max(0, breadth(new) - breadth(old))))
    return Change(words, lexical, grammar, order, size)


def repeats(before, after):
    """Price only new close repetitions or a substantial reduction of the gap."""
    penalty = count = 0
    for width, window in ((1, 24), (2, 48)):
        previous = defaultdict(list)

        def original(i):
            start = after[i].origin
            if start is None:
                return None
            for k in range(width):
                w = after[i+k]
                if w.origin != start + k or w.lemma != before[w.origin].lemma:
                    return None
                if k and w.initial:
                    return None
            return start

        for i in range(len(after) - width + 1):
            if width == 2 and after[i+1].initial:
                continue
            word = after[i]
            key = tuple(w.lemma for w in after[i:i+width])
            for j in reversed(previous[key]):
                gap = i - j
                if gap > window:
                    break
                x, y = original(i), original(j)
                initial = word.initial and after[j].initial
                if x is not None and y is not None:
                    newly_initial = initial and not (before[x].initial and before[y].initial)
                    if not newly_initial and abs(x - y) <= gap + max(2, gap // 3):
                        continue
                if width == 2:
                    extra = 6 * (1 - gap / 64)
                elif gap == 1:
                    extra = 15
                elif initial:
                    extra = 4
                elif word.pos in _FUNCTION:
                    extra = 1.5 if gap <= 3 else 0
                else:
                    extra = 6 * (1 - gap / 30)
                count += int(extra > 0)
                penalty += extra
            previous[key].append(i)
    return count, penalty


@dataclass(frozen=True)
class Score:
    edits: int
    prior: float
    lexical: float
    grammar: float
    order: float
    size: float
    density: float
    repeats: int
    repetition: float

    @property
    def cost(self):
        return (self.prior + self.lexical + self.grammar + self.order +
                self.size + self.density + self.repetition)


class Ranker:
    """Parse once per distinct sentence version, within a single document."""

    def __init__(self, text: str, bank, parser=None):
        self.text = text
        self.bank = tuple(bank)
        self.parser = parser or _load("ru", Path(os.environ["WASSERMARK_UDPIPE"]))
        self.parts = _pieces(text)
        self.index = dict(zip(self.parts.starts, range(len(self.parts.starts))))
        self.tokens = [[] for _ in range(self.parts.n)]
        if not self.parts.n:
            raise ValueError("the source needs words")
        g = 0
        for match in _TOKEN.finditer(text):
            if match.start() in self.index:
                g = self.parts.groups[self.index[match.start()]]
            self.tokens[g].append(match)
        self.trees = []
        self.spans = {}
        self.cache = {}
        self.offset = []
        self.before = []
        for g, tokens in enumerate(self.tokens):
            self.offset.append(len(self.before))
            tree = self._parse(tuple(m.group() for m in tokens))
            self.trees.append(tree)
            self.before.extend(self.version(g, ()).words)
            for i, m in enumerate(tokens):
                self.spans[m.start()] = g, i
        for e in self.bank:
            if (e.start not in self.index or e.end not in self.parts.ends or
                    not e.text or not e.text[0].isalnum() or not e.text[-1].isalnum() or
                    not e.start < e.end or END_RE.search(text[e.start:e.end]) or END_RE.search(e.text)):
                raise ValueError("expected an edit within one sentence, aligned to words")
        self.price = {e: self.score((e,)).cost for e in self.bank}

    def _parse(self, tokens):
        tree = self.parser.parse(tokens)
        if not tree or len(tree) != len(tokens):
            raise ValueError("unaligned UDPipe parse")
        return tree

    def version(self, g, edits):
        key = g, edits
        if key in self.cache:
            return self.cache[key]
        old = self.trees[g]
        tokens = self.tokens[g]
        changed, spans = [], []
        stop = 0
        for e in edits:
            group, a = self.spans[e.start]
            if group != g or a < stop:
                raise ValueError("overlapping or misplaced edits")
            b = next(i+1 for i in range(a, len(tokens)) if tokens[i].end() == e.end)
            changed.extend(m.group() for m in tokens[stop:a])
            c = len(changed)
            changed.extend(_TOKEN.findall(e.text))
            spans.append((a, b, c, len(changed)))
            stop = b
        changed.extend(m.group() for m in tokens[stop:])
        new = self._parse(tuple(changed)) if edits else old
        item = _change(old, new, spans, self.offset[g])
        self.cache[key] = item
        return item

    def density(self, edits):
        """One unit per same-sentence pair and more for consecutive changes."""
        return sum(1 + .5 * max(0, 5 - (self.index[b.start] - self.index[a.start]))
                   for a, b in combinations(edits, 2))

    def score(self, edits: tuple[Edit, ...]):
        groups = defaultdict(list)
        for e in sorted(edits, key=lambda x: x.start):
            groups[self.spans[e.start][0]].append(e)
        versions = [self.version(g, tuple(groups[g])) for g in range(self.parts.n)]
        after = [w for v in versions for w in v.words]
        count, penalty = repeats(self.before, after)
        # Reparse jointly. Limit the benefit of interactions that happen to
        # erase a warning in the isolated parses.
        floor = sum(self.version(self.spans[e.start][0], (e,)).cost for e in edits)
        excess = max(0, floor - sum(v.cost for v in versions))
        return Score(len(edits), sum(1.8 + 5 * max(0, e.cost - 1) for e in edits),
                     sum(v.lexical for v in versions), sum(v.grammar for v in versions),
                     sum(v.order for v in versions), sum(v.size for v in versions),
                     sum(self.density(group) for group in groups.values()) + .5 * excess,
                     count, penalty)
