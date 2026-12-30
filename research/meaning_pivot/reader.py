"""S97 blind one-string reader. No article records, candidates or expected payload."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

from research.meaning_joint.codec import Reader, admissible, words
from research.meaning_joint.byte_codec import ByteReader
from wassermark.abstract_code import split

LIMIT = 4
MODES = ('pivot', 'strict', 'last')
ALL_MODES = MODES + ('skip',)
CYRILLIC = re.compile('['+''.join(chr(i) for i in range(0x400,0x500) if chr(i).isalpha())+']')
LATIN = re.compile('[A-Za-z]')


def normal(text):
    return ' '.join(text.split())


def language(text):
    cyr, lat = len(CYRILLIC.findall(text)), len(LATIN.findall(text))
    return 'ru' if cyr > lat else 'en' if lat > cyr else None


@dataclass(frozen=True)
class Orbit:
    form: str
    steps: int
    lead: int | None
    period: int | None


def orbit(text, transition, limit=LIMIT):
    """Stop at a repeated exact state. Only the eventual cycle can give a representative."""
    states, visited = [text], {text:0}
    for i in range(1, limit+1):
        next_text = transition(states[-1])
        if next_text in visited:
            first = visited[next_text]
            return Orbit(min(states[first:]), i, first, i-first)
        visited[next_text] = i
        states.append(next_text)
    return Orbit(states[-1], limit, None, None)


class Canonical:
    """Callbacks accept a single phrase and implement fixed, direction-specific models."""

    def __init__(self, translate, reverse, limit=LIMIT, parse=split):
        self.parse = parse
        self.translate = translate
        self.reverse = reverse
        self.limit = limit
        self.cycle = lru_cache(maxsize=16384)(lambda y: orbit(y, self.transition, limit))

    def transition(self, phrase):
        return self.translate(self.reverse(phrase))

    def english(self, text):
        if not admissible(words(text)):
            return None
        branch = language(text)
        if branch == 'en':
            return normal(text)
        if branch == 'ru':
            return ' '.join(self.translate(s) for s in split(text))
        return None

    def mapped(self, english, mode):
        if mode not in ALL_MODES:
            raise ValueError('Unknown English canonicalization rule')
        if not english:
            return None
        if mode == 'pivot':
            return english
        paths = [self.cycle(s) for s in self.parse(english)]
        if mode == 'strict' and any(p.period is None for p in paths):
            return None
        return ' '.join(p.form for p in paths if mode != 'skip' or p.period is not None)

    def form(self, text, mode):
        return self.mapped(self.english(text), mode)


def final_reader(seed, bits):
    if bits == 4:
        return Reader(seed, 7)
    if bits == 8:
        return ByteReader(seed)
    raise ValueError('Choose an agreed payload width')


class PivotReader:
    def __init__(self, canonical, mode, seed, bits):
        self.canonical = canonical
        self.mode = mode
        self.read_number = final_reader(seed, bits)

    def __call__(self, text):
        content = self.canonical.form(text, self.mode)
        return self.read_number(content) if content else None


def profile(canonical, english):
    paths = [canonical.cycle(y) for y in english]
    return dict(total=len(paths), unresolved=sum(p.period is None for p in paths),
                lead_period=Counter(f'{p.lead}/{p.period}' for p in paths if p.period))
