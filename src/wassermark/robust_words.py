"""B2. Blind single-word correction on an editor-supplied phrase lattice.

A word has one of 17 colours. No text, word order, message or source template
is stored by the receiver. The small public colour dictionary was designed on
the lunar example. Coverage on an unseen lattice can be *much* lower.

One operation means insertion, deletion or substitution of a single token in
wordcode.words(text). The statistical bound assumes a fresh independent offset.
See research/robust_words/PROTOCOL.md for the model and the transfer evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import isfinite, prod
from pathlib import Path
import secrets

from .live_mark import MarkError, material
from .wordcode import MIN_WORDS, VALUES, words


RADICES = (3,) * 10 + (2,) * 5
SIZE = prod(RADICES)
ZERO = (0,) * len(RADICES)
COLOURS = (ZERO, *(tuple(int(i == k) for i in range(15)) for k in range(15)), (2, *ZERO[1:]))
# These individual-word colours are calibrated, not generic synonyms.
# No phrase match or nearest-source comparison is involved.
VOCABULARY = (
    "в вот другую ее земли кажется как лунные луны мы на наблюдаем наши ночью одна однако "
    "перемещается по пока после почему с свой сменяют солнца стороны часть",
    "выглядит", "ночное время заката", "самом деле действительности", "видим глаза воспринимают",
    "солнечный луной", "когда мере того", "движется проходит путь", "нам нашей планеты",
    "поэтому именно", "меняются друг друга", "очень", "орбите", "становится", "доля",
    "поверхности", "нередко",
)
_FIXED = {w: i for i, group in enumerate(VOCABULARY) for w in group.split()}


def _plus(x, y):
    return tuple((a+b) % m for a, b, m in zip(x, y, RADICES, strict=True))


def _minus(x, y):
    return tuple((a-b) % m for a, b, m in zip(x, y, RADICES, strict=True))


def _expand(index):
    values = []
    for m in RADICES:
        index, coordinate = divmod(index, m)
        values.append(coordinate)
    return tuple(values)


CENTRES = tuple(tuple((j & mask).bit_count() % 2 for mask in range(1, 16))
                for j in range(VALUES)) + ((2,)*10 + (0,)*5,)
ERRORS = frozenset(_minus(a, b) for a in COLOURS for b in COLOURS)
_READ = {_plus(c, d): i for i, c in enumerate(CENTRES) for d in ERRORS}
if len(_READ) != len(CENTRES) * len(ERRORS):
    raise ArithmeticError("overlapping message neighbourhoods")
ALPHA = len(_READ) / SIZE
EXACT = len(CENTRES) / SIZE

# Bound the memory of generic, high-entropy user-supplied lattices. The common
# disjoint-coordinate case uses no search and is not subject to this bound.
_MAX_STATES = 65_536
_MAX_WORK = 300_000


@dataclass(frozen=True)
class _Edge:
    delta: tuple[int, ...]
    cost: float
    option: int
    extra: int


def _check_boundaries(previous, following):
    # A boundary is unsafe whenever two adjacent characters could join a token.
    for a in previous:
        for b in following:
            if words(a+b) != words(a) + words(b):
                raise ValueError("alternatives must preserve word boundaries")


def _separate(groups, target):
    """Solve independent coordinates directly. Return False for coupled spans."""
    occupied = set()
    supports = []
    for group in groups:
        active = {i for edge in group for i, d in enumerate(edge.delta) if d}
        if occupied & active:
            return False
        occupied.update(active)
        supports.append(active)
    if any(v and j not in occupied for j, v in enumerate(target)):
        return None
    path = []
    for group, active in zip(groups, supports, strict=True):
        best = min(((e.cost, e.option) for e in group if all(
            e.delta[j] == target[j] for j in active)), default=None)
        if best is None:
            return None
        path.append(best[1])
    return path


def _half(groups, ids, need):
    """Keep the cheapest path per (syndrome, capped extra word count)."""
    table = {(ZERO, 0): (0., ())}
    work = 0
    for j in ids:
        work += len(table) * len(groups[j])
        if work > _MAX_WORK:
            raise MarkError("Слишком много связанных вариантов для быстрого поиска. Метка не поставлена.")
        new = {}
        for (total, length), (cost, path) in table.items():
            for e in groups[j]:
                state = (_plus(total, e.delta), min(need, length+e.extra))
                candidate = (cost+e.cost, (*path, e.option))
                if state not in new or candidate < new[state]:
                    new[state] = candidate
        if len(new) > _MAX_STATES:
            raise MarkError("Слишком много связанных вариантов для быстрого поиска. Метка не поставлена.")
        table = new
    return table


def _choose(groups, target, need):
    if not need:
        direct = _separate(groups, target)
        if direct is not False:
            return direct
    # Match the two halves by complementary syndrome, not a Cartesian product.
    sides, sizes = ([], []), [1, 1]
    for j in sorted(range(len(groups)), key=lambda i: -len(groups[i])):
        side = int(sizes[1] < sizes[0])
        sides[side].append(j)
        sizes[side] = min(_MAX_STATES+1, sizes[side] * len(groups[j]))
    left, right = (_half(groups, side, need) for side in sides)
    best = None
    for (delta, length), (cost, path) in left.items():
        complement = _minus(target, delta)
        for extra in range(need-length, need+1):
            match = right.get((complement, extra))
            if match is not None:
                candidate = (cost+match[0], path+match[1])
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        return None
    result = [0] * len(groups)
    for j, option in zip(sides[0]+sides[1], best[1], strict=True):
        result[j] = option
    return result


class RobustWords:
    """A fixed unordered word-colour reader. No serialised text or prompt."""

    def __init__(self, key: bytes, offset: int, *, calibrated=True):
        if not isinstance(key, bytes) or not 1 <= len(key) <= 64:
            raise ValueError("invalid word colour key")
        if type(offset) is not int or not 0 <= offset < SIZE:
            raise ValueError("invalid offset")
        self.key = key
        self.offset = _expand(offset)
        self.calibrated = calibrated

    @classmethod
    def load(cls, root):
        """Generate the two independent materials once in a private directory."""
        root = Path(root)
        key = material(root/"colour-b2-v1.wmkey", 32)
        path = root/"shift-b2-v1.wmkey"
        if not path.exists():
            with path.open("xb") as file:
                path.chmod(0o600)
                file.write(secrets.randbelow(SIZE).to_bytes(4, "little"))
        return cls(key, int.from_bytes(material(path, 4), "little"))

    def _colour(self, word):
        if self.calibrated and word in _FIXED:
            return _FIXED[word]
        raw = hashlib.blake2b(word.encode(), key=self.key, digest_size=8).digest()
        return int.from_bytes(raw, "little") % len(COLOURS)

    def _sum(self, tokens):
        counts = [0] * len(COLOURS)
        for token in tokens:
            counts[self._colour(token)] += 1
        counts[1] -= counts[-1]
        return tuple(v % m for v, m in zip(counts[1:-1], RADICES, strict=True))

    def detect(self, text):
        tokens = words(text)
        v = _plus(self._sum(tokens), self.offset)
        message = _READ.get(v) if len(tokens) >= MIN_WORDS else None
        exact = message is not None and v == CENTRES[message]
        found = message is not None
        return dict(channel="words", rule="robust_words", detected=found, count=len(tokens),
                    number=message if found and message < VALUES else None, exact=exact,
                    p=EXACT if exact else ALPHA if found else 1., nominal=ALPHA)

    def _groups(self, text, slots):
        groups, previous, cursor, lower = [], set(), 0, 0
        for slot in slots:
            if not cursor <= slot.start < slot.end <= len(text) or not slot.options:
                raise ValueError("invalid or overlapping rewrite intervals")
            gap = text[cursor:slot.start]
            if gap:
                _check_boundaries(previous, {gap[0]})
                previous = {gap[-1]}
                lower += len(words(gap))
            old = text[slot.start:slot.end]
            if not any(o.text == old for o in slot.options):
                raise ValueError("the original wording must be an option")
            ref = self._sum(words(old))
            tokens = [words(o.text) for o in slot.options]
            if not all(tokens) or any(o.cost < 0 or not isfinite(o.cost) for o in slot.options):
                raise ValueError("each alternative needs words and a finite nonnegative cost")
            _check_boundaries(previous, {o.text[0] for o in slot.options})
            previous = {o.text[-1] for o in slot.options}
            base = min(map(len, tokens))
            lower += base
            groups.append(tuple(_Edge(_minus(self._sum(t), ref), float(o.cost), i, len(t)-base)
                                for i, (o, t) in enumerate(zip(slot.options, tokens, strict=True))))
            cursor = slot.end
        rest = text[cursor:]
        if rest:
            _check_boundaries(previous, {rest[0]})
            lower += len(words(rest))
        return groups, max(0, MIN_WORDS+1-lower)

    def mark(self, text, slots, number=None):
        """Return the cheapest approved wording at the exact target or abstain."""
        if number is not None and (type(number) is not int or not 0 <= number < VALUES):
            raise MarkError("Нужно целое число от 0 до 15.")
        tokens = words(text)
        if len(tokens) < MIN_WORDS+1:
            raise MarkError("Для устойчивой передачи нужно хотя бы девять слов.")
        slots = tuple(slots)
        groups, need = self._groups(text, slots)
        target = CENTRES[VALUES if number is None else number]
        delta = _minus(target, _plus(self._sum(tokens), self.offset))
        path = _choose(groups, delta, need)
        if path is None:
            raise MarkError("Не хватило равноценных формулировок для устойчивой метки.")
        out, cursor = [], 0
        for s, j in zip(slots, path, strict=True):
            out.extend((text[cursor:s.start], s.options[j].text))
            cursor = s.end
        out.append(text[cursor:])
        result = "".join(out)
        verification = self.detect(result)
        if not verification["exact"] or verification["number"] != number or verification["count"] <= MIN_WORDS:
            raise MarkError("Устойчивость после правки не подтверждена. Метка не поставлена.")
        return result, verification
