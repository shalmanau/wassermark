"""Development for S58c. One open question about two verbatim passages."""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .quotes import (ALPHA, DOMAIN, END, EXTRA, LETTERS, LOW, SEP, STEP, TOKEN,
                     Refusal, letters, message, payload, words)

LEADS = (
    "О чём идёт речь в отрывке",
    "Какую деталь биографии раскрывает цитата",
    "Что мы узнаём о человеке из слов",
    "Как можно пересказать своими словами отрывок",
    "Что означает в тексте фраза",
    "Какую подробность из жизни человека передают слова",
    "Какие сведения о человеке содержатся в отрывке",
    "О чём рассказывает автор в отрывке",
    "Как бы вы объяснили смысл слов",
    "Что важного для понимания биографии сказано в отрывке",
    "Какая деталь из жизни человека отражена в словах",
    "О каком факте из биографии говорится в отрывке",
    "Что известно о человеке благодаря фразе",
    "Какие сведения из текста передают слова",
    "Что вы узнали из отрывка",
    "Как своими словами объяснить фрагмент",
    "Что становится понятно из слов",
    "Что именно в рассказе описывают слова",
    "Какое событие в жизни человека описывает фрагмент",
    "О чём можно судить по фрагменту",
    "Какая подробность биографии стоит за словами",
    "Что вам стало известно о человеке из цитаты",
    "Как понять в контексте биографии слова",
    "Какой эпизод описан в отрывке",
)
LINKS = (
    "а о чём говорит фраза",
    "и что к этому добавляют слова",
    "а что мы узнаём из другого отрывка",
    "и какую деталь раскрывает фрагмент",
    "и что можно узнать из слов",
    "а какая подробность стоит за словами",
    "и чем дополняет рассказ цитата",
    "а как вы понимаете слова",
    "и о чём идёт речь в отрывке",
    "а что сказано о человеке в цитате",
    "и что важного сообщает фраза",
    "а как можно пересказать отрывок",
    "и что добавляет второй фрагмент",
    "а какой факт из биографии отражён в словах",
    "и на что указывает другая цитата",
    "а что в этом тексте означают слова",
    "и какие сведения можно извлечь из фрагмента",
    "а о какой подробности биографии мы узнаём из слов",
    "и как своими словами передать смысл отрывка",
    "а какой эпизод описывает фрагмент",
    "и что ещё о человеке говорит цитата",
    "а как вы объясните смысл фразы",
    "и какая часть рассказа отражена в словах",
    "а что ещё нам сообщает автор словами",
)
LENGTHS = range(4, 15)


def diff(x, y):
    return sum(a != b for a, b in zip(x, y))


def _pack(phrases):
    out = []
    for phrase in phrases:
        data = words(phrase)
        if all(diff(data, prev) >= 3 for _, prev in out):
            out.append((phrase, data))
    return tuple(out)


HEADS = _pack(LEADS)
BRIDGES = _pack(LINKS)
F = len(HEADS)*len(BRIDGES)


def endpoints(source, passages, radius, gaps):
    """Match exact contiguous spans against the observed body, by word tokens."""
    found = []
    for snippet in passages:
        key = (snippet, radius)
        if key not in gaps:
            valid = []
            for start in range(len(source) - len(snippet)+1):
                d = 0
                for k, token in enumerate(snippet):
                    d += token != source[start+k]
                    if d > radius:
                        break
                if d <= radius:
                    valid.append((start, d))
            gaps[key] = valid
        if not gaps[key]:
            return
        found.append(gaps[key])
    for a, da in found[0]:
        for b, db in found[1]:
            if (da+db <= radius and
                    (a+len(passages[0]) <= b or b+len(passages[1]) <= a)):
                yield a, b


@dataclass(frozen=True)
class Space:
    n: int
    blocks: tuple
    starts: tuple
    q: int
    mult: int
    inv: int
    g: int
    low: int
    full: int
    price: Fraction

    def unrank(self, rank):
        block, a = divmod(rank, self.q)
        frame = (block + (a*37 + a//997)) % F
        x = (self.mult*a + frame*self.q//F) % self.q
        h = bisect_right(self.starts, x)-1
        left_n, right_n, swap = self.blocks[h]
        i = x-self.starts[h]
        y = (1+math.isqrt(8*i+1))//2
        u, v = i-math.comb(y, 2), y+left_n-1
        positions = ((u, left_n), (v, right_n))
        return positions[::-1] if swap else positions, frame

    def rank(self, pos, frame):
        (u, a), (v, b) = sorted(pos)
        if u+a > v or v+b > self.n:
            raise Refusal("Неверные границы отрывков")
        h = self.blocks.index((a, b, pos[0][0] > pos[1][0]))
        x = self.starts[h] + math.comb(v-a+1, 2) + u
        if x >= self.q:
            raise Refusal("Вне таблицы")
        a = ((x - frame*self.q//F)*self.inv) % self.q
        block = (frame - (a*37+a//997)) % F
        return self.q*block+a

    def labels(self, m):
        if -257 <= m < LETTERS:
            return range(m % STEP, self.low*STEP, STEP)
        if LETTERS <= m < 65536:
            return range(self.low*STEP + m-LETTERS, self.low*STEP + self.full*EXTRA, EXTRA)
        raise Refusal("Недопустимый формат")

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


@lru_cache(maxsize=256)
def space(n, alpha=ALPHA):
    if not 30 <= n <= 300:
        raise Refusal("Нужно от 30 до 300 слов")
    blocks, starts, size = [], [], 0
    for a in LENGTHS:
        for b in LENGTHS:
            for reverse in (False, True):
                starts.append(size)
                blocks.append((a, b, reverse))
                size += math.comb(n-a-b+2, 2)
    q = size//LETTERS*LETTERS
    g = q*F
    atom = Fraction((DOMAIN+g-1)//g, DOMAIN)
    level = Fraction(str(alpha))
    if not 0 < level <= Fraction(1, 100):
        raise ValueError("Invalid budget")
    slots = level//atom
    low = min(12000, slots//LOW)
    full = 0
    mult = 104729
    while math.gcd(q, mult) != 1:
        mult += 2
    assert STEP*low+EXTRA*full <= g
    return Space(n,tuple(blocks),tuple(starts),q,mult,pow(mult,-1,q),g,low,full,
                 (LOW*low+EXTRA*full)*atom)


def render(source, positions, frame, matches=None):
    if matches is None:
        matches = tuple(TOKEN.finditer(source))
    lead, link = divmod(frame, len(BRIDGES))
    intro = HEADS[lead][0]
    bridge = BRIDGES[link][0]
    x, y = [source[matches[i].start():matches[i+l-1].end()] for i, l in positions]
    separator = "," if bridge.startswith("а ") else ""
    return f"{intro} «{x}»{separator} {bridge} «{y}»?"


def rank_question(source, query, cap, radius):
    data = words(query)
    ranks = set()
    cache = {}
    for lead, (_, head) in enumerate(HEADS):
        d = diff(head, data)
        if d > radius or len(data) < len(head)+8:
            continue
        for link, (_, mid) in enumerate(BRIDGES):
            rest = len(data)-len(head)-len(mid)
            if not 2*min(LENGTHS) <= rest <= 2*max(LENGTHS):
                continue
            for a in LENGTHS:
                b = rest-a
                if b not in LENGTHS:
                    continue
                i = len(head)+a
                left = radius-d-diff(data[i:i+len(mid)], mid)
                if left < 0:
                    continue
                passages = data[len(head):i], data[-b:]
                frame = lead*len(BRIDGES)+link
                for u,v in endpoints(source, passages, left, cache):
                    try:
                        ranks.add(cap.rank(((u,a),(v,b)), frame))
                    except Refusal:
                        continue
                    if len(ranks) > 1:
                        raise Refusal("Неоднозначные цитаты")
    if len(ranks) != 1:
        raise Refusal("Не найден однозначный вопрос")
    return ranks.pop()


def parse(text, *, alpha=ALPHA):
    if not isinstance(text, str) or len(text) > 16000:
        raise Refusal("Слишком длинная строка")
    sep = tuple(SEP.finditer(text))
    if not sep or len(text)-sep[-1].end() > 900:
        raise Refusal("Не найден последний вопрос")
    source = words(text[:sep[-1].start()])
    cap = space(len(source), alpha)
    return cap, rank_question(source, text[sep[-1].end():], cap, 1)


def read(text, shift, *, alpha=ALPHA):
    cap, r = parse(text, alpha=alpha)
    if not isinstance(shift, int) or not 0 <= shift < DOMAIN:
        raise Refusal("Неверный сдвиг")
    return payload(cap.index((r-shift) % cap.g))
