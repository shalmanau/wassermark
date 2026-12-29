"""S58b. A public four-quote reading exercise with one substituted word."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

TOKEN = re.compile(r"[^\W_]+(?:[-‐‑][^\W_]+)*")
END = re.compile("[.!?…]")
SEP = re.compile(r"(?<=[.!?…])\s+(?=\S)")
ALPHA = Fraction(1, 1000)
DOMAIN = 1 << 256
LETTERS = 26*26
STEP = LETTERS*2
EXTRA = 65536 - LETTERS
LOW = 257 + LETTERS
WIDTH = 4
MASK = (None,)*WIDTH
MAX_WORDS = 300


class Refusal(ValueError):
    """No unique reading, no appropriate exercise or insufficient space."""


def words(s):
    return tuple(m.group().casefold().replace("ё", "е") for m in TOKEN.finditer(s))


@dataclass(frozen=True)
class Frame:
    start: str
    link: str
    last: str
    pattern: tuple
    gaps: tuple


def _frames():
    """Greedy packing with three differences outside *both* sets of gaps."""
    openings = (
        "Какой фрагмент находится", "Что можно прочитать", "Какая цитата встречается",
        "Какой из двух отрывков встречается", "Какую из двух цитат можно найти",
        "Какой из этих фрагментов вы прочитали", "Какая из цитат стоит",
        "Какой из этих отрывков находится", "Какой отрывок можно найти",
        "Какое сочетание слов встречается", "Какой фрагмент вы заметили",
        "Какая из этих цитат встречается",
    )
    scopes = ("", "в тексте", "в этом рассказе", "в этой биографии")
    spans = (("между словами", "и"), ("после слов", "но до слов"),
             ("между фрагментами", "и"), ("после", "но до"))
    kept = []
    for intro in openings:
        for scope in scopes:
            for span, link in spans:
                if "фрагмент" in span and "фрагмент" in intro:
                    continue
                start = " ".join(x for x in (intro, scope, span) if x)
                left, between = words(start), words(link)
                pattern = left + MASK + between + MASK + MASK + ("или",) + MASK
                a = len(left)
                b = a + WIDTH + len(between)
                gaps = (a, b, b+WIDTH, b+2*WIDTH+1)
                if all(len(other.pattern) != len(pattern) or
                       sum(x is not None and y is not None and x != y
                           for x, y in zip(other.pattern, pattern)) >= 3 for other in kept):
                    kept.append(Frame(start, link, "или", pattern, gaps))
    return tuple(kept)


FRAMES = _frames()
BY_LENGTH = defaultdict(list)
for _i, _frame in enumerate(FRAMES):
    BY_LENGTH[len(_frame.pattern)].append((_i, _frame))


def signature(question):
    data = words(question)
    compatible = []
    for i, frame in BY_LENGTH[len(data)]:
        mismatches = sum(x is not None and x != y for x, y in zip(frame.pattern, data))
        if mismatches <= 1:
            compatible.append((i, frame, mismatches))
    if len(compatible) != 1:
        raise Refusal("Рамка вопроса не распознана")
    i, frame, mismatches = compatible[0]
    return i, tuple(data[g:g+WIDTH] for g in frame.gaps), mismatches


def _rank(indices):
    # Subtract (WIDTH-1)*j to obtain four ordinary strictly increasing indices.
    a, b, c, d = (x - (WIDTH-1)*j for j, x in enumerate(indices))
    return a + math.comb(b, 2) + math.comb(c, 3) + math.comb(d, 4)


def _unrank(index, top):
    coords = []
    for k in (4, 3, 2, 1):
        lo, hi = k-1, top
        while hi > lo+1:
            mid = (lo+hi)//2
            if math.comb(mid, k) <= index:
                lo = mid
            else:
                hi = mid
        coords.append(lo + (WIDTH-1)*(k-1))
        index -= math.comb(lo, k)
        top = lo
    return tuple(reversed(coords))


def _roles(sites, orientation):
    w, x, y, z = sites
    a, b, right, other = (w, y, x, z) if orientation < 2 else (x, z, y, w)
    return (a, b, right, other) if orientation % 2 == 0 else (a, b, other, right)


def _orientation(sites, roles):
    for i in range(4):
        if _roles(sites, i) == roles:
            return i
    raise Refusal("Альтернативы не дают однозначного ответа")


def letters(i):
    if not 0 <= i < LETTERS:
        raise Refusal("Неверная пара букв")
    return bytes((97 + i//26, 97 + i%26))


# Index 0..675 denotes two lower-case letters, 676..65535 the other byte pairs.
def message(raw):
    if raw is None:
        return -257
    if not isinstance(raw, bytes) or len(raw) not in (1, 2):
        raise Refusal("Доступны присутствие и один или два байта")
    if len(raw) == 1:
        return raw[0] - 256
    a, b = raw
    if 97 <= a <= 122 and 97 <= b <= 122:
        return 26*(a-97)+b-97
    skipped = 26 * min(26, max(0, a-97)) + 26*int(97 <= a <= 122 and b > 122)
    return LETTERS + 256*a+b-skipped


def payload(m):
    if m == -257:
        return None
    if -256 <= m < 0:
        return bytes([m+256])
    if 0 <= m < LETTERS:
        return letters(m)
    if not LETTERS <= m < 65536:
        raise Refusal("Недопустимый ранг")
    j = m - LETTERS
    if j >= 97*256:
        if j >= 97*256+26*230:
            j += LETTERS
        else:
            a, b = divmod(j - 97*256, 230)
            return bytes((97+a, b + (26 if b >= 97 else 0)))
    return j.to_bytes(2, "big")


@dataclass(frozen=True)
class Capacity:
    n: int
    q: int
    multiplier: int
    inverse: int
    g: int
    low: int
    full: int
    bound: Fraction

    def labels(self, m):
        if -257 <= m < LETTERS:
            return range(m % STEP, self.low*STEP, STEP)
        if LETTERS <= m < 65536:
            return range(self.low*STEP + m-LETTERS, self.low*STEP + self.full*EXTRA, EXTRA)
        raise Refusal("Недопустимое сообщение")

    def index(self, u):
        if not 0 <= u < self.low*STEP + self.full*EXTRA:
            raise Refusal("Нет метки")
        if u < self.low*STEP:
            m = u % STEP
            if m < LETTERS:
                return m
            if m >= STEP-257:
                return m-STEP
            raise Refusal("Пустая ячейка")
        return LETTERS+(u-self.low*STEP) % EXTRA

    def sites(self, rank):
        block, a = divmod(rank, self.q)
        x = a*self.multiplier % self.q
        part, order = divmod(x, 4)
        sites = _unrank(part, self.n-4*(WIDTH-1))
        orientation = (order + part) % 4
        frame = (block + x//13 + x%7) % len(FRAMES)
        return _roles(sites, orientation), frame, 1+orientation % 2

    def rank(self, roles, frame):
        sites = sorted(roles)
        if any(b-a < WIDTH for a, b in zip(sites, sites[1:])):
            raise Refusal("Наложение цитат")
        part = _rank(sites)
        orientation = _orientation(sites, roles)
        x = 4*part + (orientation-part) % 4
        if x >= self.q:
            raise Refusal("Вне таблицы")
        a = x*self.inverse % self.q
        block = (frame - x//13 - x%7) % len(FRAMES)
        return self.q*block + a


@lru_cache(maxsize=256)
def capacity(n, alpha=ALPHA):
    if not 4*WIDTH <= n <= MAX_WORDS:
        raise Refusal("Нужно от 16 до 300 слов")
    level = Fraction(str(alpha))
    if not 0 < level <= 1:
        raise ValueError("Invalid budget")
    count = 4*math.comb(n-4*(WIDTH-1), 4)
    q = count//LETTERS*LETTERS
    if q < LETTERS:
        raise Refusal("Недостаточно мест для двух букв")
    g = q*len(FRAMES)
    atom = Fraction((DOMAIN+g-1)//g, DOMAIN)
    slots = level//atom
    low = min(768, max(min(96, slots//LOW), (slots*2)//(3*LOW)))
    full = min(20, (slots-LOW*low)//EXTRA)
    mult = 104729
    while math.gcd(q, mult) != 1:
        mult += 2
    assert STEP*low+EXTRA*full <= g
    return Capacity(n, q, mult, pow(mult, -1, q), g, low, full,
                    (LOW*low+EXTRA*full)*atom)


def _positions(body, quotes, errors=0):
    """At most one public decision. No key is available to this routine."""
    sites = []
    for quote in quotes:
        candidates = []
        for i in range(len(body)-WIDTH+1):
            d = sum(body[i+j] != quote[j] for j in range(WIDTH))
            if d <= 1:
                candidates.append((i, d))
        if len(candidates) != 1:
            raise Refusal("У цитаты нет однозначного места")
        i, d = candidates[0]
        errors += d
        sites.append(i)
    if errors > 1:
        raise Refusal("Более одного расхождения")
    return tuple(sites)


def parse(text, *, alpha=ALPHA, known=False):
    if not isinstance(text, str) or len(text) > 16000:
        raise Refusal("Слишком длинная строка")
    sep = tuple(SEP.finditer(text))
    if not sep or len(text)-sep[-1].end() > 900:
        raise Refusal("Не найден последний вопрос")
    body = words(text[:sep[-1].start()])
    cap = capacity(len(body), alpha)
    query = text[sep[-1].end():]
    if known:
        try:
            return parse(text, alpha=alpha, known=False)
        except Refusal:
            pass
        # Locate a shifted set of four windows in the same order, even after
        # freely rewriting the scaffold. Reject extra or non-distinct matches.
        data = words(query)
        inventory = {body[i:i+WIDTH] for i in range(len(body)-WIDTH+1)}
        seq = [data[i:i+WIDTH] for i in range(len(data)-WIDTH+1)
               if data[i:i+WIDTH] in inventory]
        if len(seq) != 4:
            raise Refusal("Требуются четыре дословные цитаты")
        positions = _positions(body, seq)
        f = 0
    else:
        f, quotes, errors = signature(query)
        positions = _positions(body, quotes, errors)
    return cap, cap.rank(positions, f)


def read(text, shift, *, alpha=ALPHA, known=False):
    cap, r = parse(text, alpha=alpha, known=known)
    if not isinstance(shift, int) or not 0 <= shift < DOMAIN:
        raise Refusal("Неверный сдвиг")
    if known:
        return letters((r-shift) % LETTERS)
    return payload(cap.index((r-shift) % cap.g))


# Only the writer uses these lexical preferences.
BAD_END = frozenset("""
в во и но а без как что чтобы если до на от за о об для у по при с со
к не да или между под над из перед из-за для чем ни ей ее его их когда
еще хотя где лишь также потому уже только после среди над будто через
этот эта это эти той том тех ее свою свой свои его которой который которую
он она они оно я мы вы меня нас его мне ему им ей сам было были два три четыре пять
""".split())
BAD_START = frozenset("и но однако чем или что чтобы когда а зато либо который которую".split())


class Writer:
    def __init__(self, source, alpha=ALPHA):
        self.alpha = alpha
        if not source or len(source) > 14500 or source.rstrip()[-1] not in ".!?…":
            raise Refusal("Нужно законченное предложение")
        self.source = source
        body = words(source)
        self.cap = capacity(len(body), alpha)
        matches = tuple(TOKEN.finditer(source))
        windows = [body[i:i+WIDTH] for i in range(len(body)-WIDTH+1)]
        # A second window at distance <=2 agrees on at least two coordinates.
        # Mark both windows for each such pair of equal tokens.
        close = set()
        for a, b in combinations(range(WIDTH), 2):
            seen = {}
            for i, w in enumerate(windows):
                k = w[a], w[b]
                if k in seen:
                    close.update((i, seen[k]))
                else:
                    seen[k] = i
        self.scores, self.fragments = {}, {}
        for i, w in enumerate(windows):
            if i in close:
                continue
            frag = source[matches[i].start():matches[i+WIDTH-1].end()]
            if len(frag) > 100 or not re.fullmatch(r"[а-яА-ЯёЁ ,\-‐‑]+", frag):
                continue
            concrete = sum(len(t) >= 5 and t not in BAD_END for t in w)
            if concrete < 1 or w[-1] in BAD_END:
                continue
            boundary = (i == 0 or bool(END.search(source[matches[i-1].end():matches[i].start()])))
            prev = body[i-1] if i else ""
            nxt = body[i+WIDTH] if i+WIDTH < len(body) else ""
            end = i+WIDTH == len(body) or not source[matches[i+WIDTH-1].end():matches[i+WIDTH].start()].isspace()
            starts = boundary or i and not source[matches[i-1].end():matches[i].start()].isspace()
            value = (min(concrete, 3) + 3*int(starts) + 3*int(end)
                     + int(len(w[-1]) >= 5) + int(nxt in BAD_START or nxt in BAD_END)
                     - 5*int(w[0] in BAD_START) - 5*int("," in frag)
                     - 5*int(not starts and prev in BAD_END - {"что", "когда", "но", "и", "а"})
                     - 4*int(not end and w[-1].endswith(("ого", "ему", "ыми", "ую", "ое", "ые", "ая", "ых", "ее", "ой", "ей")))
                     - 4*int(not end and w[-1] in {"впервые", "потом", "позже", "очень", "сразу", "затем"}))
            self.scores[i] = value
            self.fragments[i] = frag

    def render(self, positions, frame):
        a, b, x, y = (self.fragments[i] for i in positions)
        f = FRAMES[frame]
        separator = "," if f.link.startswith("но") else ""
        return f"{f.start} «{a}»{separator} {f.link} «{b}» — «{x}» {f.last} «{y}»?"

    def candidates(self, m, shift):
        if not isinstance(shift, int) or not 0 <= shift < DOMAIN:
            raise Refusal("Неверный сдвиг")
        for u in self.cap.labels(m):
            pos, frame, ans = self.cap.sites((shift+u) % self.cap.g)
            if not all(i in self.scores for i in pos):
                continue
            quality = [self.scores[i] for i in pos]
            yield min(quality), sum(quality), -u, pos, frame, ans

    def issue(self, m, shift):
        best = max(self.candidates(m, shift), default=None)
        if best is None:
            raise Refusal("Нет подходящих цитат для этого сообщения")
        _, _, _, pos, frame, ans = best
        return self.render(pos, frame), ans

    def encode(self, raw, shift):
        q, _ = self.issue(message(raw), shift)
        text = self.source+" "+q
        if read(text, shift, alpha=self.alpha) != raw:
            raise Refusal("Самопроверка не прошла")
        return text
