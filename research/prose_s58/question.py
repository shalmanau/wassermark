"""One reading-comprehension question. Experimental, no production routing."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

import pymorphy3

DOMAIN = 1 << 256
RUSSIAN = re.compile(r"[А-Яа-яЁё]+")
WORD = re.compile(r"[^\W_]+(?:[-‐‑][^\W_]+)*")
HEADS = (
    "О чём {} идёт речь", "О чём идёт речь {}",
    "О чём {} говорится", "О чём говорится {}",
    "О чём мы читаем {}", "О чём рассказывается {}",
    "О чём можно прочитать {}", "О чём {} рассказывается",
    "Что встречается {}", "Что {} встречается",
    "Что можно найти {}", "Что {} можно найти",
)
SCOPES = ("в тексте", "в этом тексте", "в биографии", "в этой биографии",
          "в рассказе", "в этом рассказе")
FRAMES = tuple((head.format(scope), variant)
               for head, scope, variant in product(HEADS, SCOPES, (0, 1)))
PREFIX = 257

# Avoid treating words in the question templates as details from the source.
STOP = set("""
текст биография рассказ автор история отрывок фрагмент упоминание слово речь
основа деталь вариант имя начало конец итог момент дело работа место время
год годик лет месяц неделя дата час день ночь пора жизнь детство возраст
семья сторона случай раз вид часть путь период число разница помощь вопрос
ответ пример очередь деньга количество способ возможность результат
рамка факт порядок событие сведение внимание тема форма дополнение
""".split())
PROPER = frozenset("Name Surn Patr Geox Orgn Trad Abbr Init".split())
CASES = ("nomn", "gent", "loct")
SINGULAR = {"sing", "plur"}


class Refusal(ValueError):
    """Missing capacity, incompatible input or non-unique reading."""


def normalize(word: str) -> str:
    return word.casefold().replace("ё", "е")


def words(sentence: str) -> tuple[str, ...]:
    return tuple(map(normalize, WORD.findall(sentence)))


@lru_cache(maxsize=1)
def _morph():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=8000)
def _parse(word: str):
    return _morph().parse(word)


@dataclass(frozen=True)
class Detail:
    index: int
    lemma: str
    nom: str
    gen: str
    prep: str
    heads: frozenset[str]


def _about(phrase: str) -> str:
    return ("об " if phrase[0] in "аиоуэ" else "о ") + phrase


FRAME_WORDS = tuple(words(head) for head, _ in FRAMES)


def _modifier(sentence, matches, i, noun):
    if i == 0 or not sentence[matches[i - 1].end():matches[i].start()].isspace():
        return None
    raw = matches[i-1].group()
    if not RUSSIAN.fullmatch(raw) or not raw.islower():
        return None
    first = _parse(raw)[0]
    if first.tag.POS != "ADJF" or {"Apro", "Anum", "Poss", "Supr"} & first.tag.grammemes:
        return None
    for p in _parse(raw):
        if (p.tag.POS == "ADJF" and p.normal_form == first.normal_form and
                p.tag.case == noun.tag.case and p.tag.number == noun.tag.number and
                (p.tag.number == "plur" or p.tag.gender == noun.tag.gender)):
            return p
    return None


def _inflections(parsed, grams):
    forms = [parsed.inflect(grams | {case}) for case in CASES]
    return [p.word for p in forms] if all(forms) else []


@lru_cache(maxsize=32)
def details(sentence: str) -> tuple[Detail, ...]:
    if len(sentence) > 16000:
        raise Refusal("Слишком длинный текст")
    matches = tuple(WORD.finditer(sentence))
    if len(matches) > 500:
        raise Refusal("Превышено 500 слов")
    nouns, counts = [], Counter()
    for i, match in enumerate(matches):
        raw = match.group()
        if not RUSSIAN.fullmatch(raw) or not 3 <= len(raw) <= 35:
            continue
        choices = _parse(raw.lower())
        counts.update({normalize(p.normal_form) for p in choices if p.tag.POS == "NOUN"})
        p = choices[0]
        if (p.tag.POS == "NOUN" and p.tag.animacy == "inan" and
                p.tag.number in SINGULAR and p.tag.case is not None and
                not PROPER.intersection(p.tag.grammemes) and p.is_known and raw.islower() and
                normalize(p.normal_form) not in STOP):
            nouns.append((i, p))
    candidates = []
    for i, p in nouns:
        lemma = normalize(p.normal_form)
        if counts[lemma] != 1:
            continue
        forms = _inflections(p, {p.tag.number})
        if not forms:
            continue
        heads = frozenset(normalize(v.word) for v in p.lexeme if v.tag.POS == "NOUN")
        if not heads or any(len(words(f)) != 1 for f in forms):
            continue
        adj = _modifier(sentence, matches, i, p)
        if adj is not None:
            extra = {p.tag.gender} if p.tag.number == "sing" and p.tag.gender else set()
            adjectives = _inflections(adj, {p.tag.number} | extra)
            if adjectives:
                forms = [a + " " + n for a, n in zip(adjectives, forms)]
        candidates.append(Detail(i, lemma, forms[0], forms[1], _about(forms[2]), heads))
    # No noun form may select two details or also occur in the template.
    count = Counter(head for d in candidates for head in d.heads)
    frame_words = set(words(" ".join(f[0] for f in FRAMES) +
                            " между упоминаниями и после упоминания но до слов о об или"))
    filtered = [d for d in candidates if not d.heads.intersection(frame_words)
                and max(count[h] for h in d.heads) == 1]
    adjectives = {normalize(d.nom.split()[0]) for d in filtered if " " in d.nom}
    filtered = [d for d in filtered if not adjectives.intersection(d.heads)]
    if len(filtered) > 24:
        filtered = [filtered[j*(len(filtered)-1)//23] for j in range(24)]
    return tuple(filtered)


def letter_index(raw: bytes) -> int:
    if len(raw) != 2 or not all(97 <= b <= 122 for b in raw):
        raise Refusal("Требуются две строчные латинские буквы")
    return 26*(raw[0]-97) + raw[1]-97


def letters(i: int) -> bytes:
    if not 0 <= i < 676:
        raise Refusal("Ранг не задаёт пару букв")
    return bytes((97 + i//26, 97 + i%26))


def message(raw: bytes | None) -> int:
    if raw is None:
        return -257
    if not isinstance(raw, bytes) or len(raw) not in (1, 2):
        raise Refusal("Доступны присутствие и один или два байта")
    if len(raw) == 1:
        return raw[0] - 256
    if raw.isalpha() and raw.islower():
        return letter_index(raw)
    a, b = raw
    skipped = 26 * min(26, max(0, a-97))
    if 97 <= a <= 122 and b > 122:
        skipped += 26
    return 676 + 256*a+b-skipped


def payload(m: int) -> bytes | None:
    if m == -257:
        return None
    if -256 <= m < 0:
        return bytes([m+256])
    if 0 <= m < 676:
        return letters(m)
    if not 676 <= m < 65536:
        raise Refusal("Ранг вне кодовой книги")
    j = m - 676
    if j >= 97*256:
        if j >= 97*256+26*230:
            j += 676
        else:
            a, b = divmod(j - 97*256, 230)
            return bytes((97+a, b + (26 if b >= 97 else 0)))
    return j.to_bytes(2, "big")


@dataclass(frozen=True)
class Price:
    messages: int
    bound: Fraction


def price(g: int, alpha=Fraction(1, 1000)) -> Price:
    level = Fraction(str(alpha))
    if not 0 < level <= 1 or g < 0:
        raise ValueError("Invalid budget")
    if g:
        per = Fraction((DOMAIN + g - 1)//g, DOMAIN)
        for blocks in (65793, 933, 257, 1):
            if blocks*per <= level:
                return Price(blocks, blocks*per)
    return Price(0, Fraction(0))


class Book:
    """Public deterministic inventory made before seeing the random shift."""

    def __init__(self, source: str, *, selected=None):
        if not source or source.rstrip()[-1] not in ".!?…":
            raise Refusal("Нужно законченное предложение")
        self.source = source
        self.items = details(source) if selected is None else selected
        self.look = {h: i for i, d in enumerate(self.items) for h in d.heads}
        self.tuples = tuple(c for c in combinations(range(len(self.items)), 4)
                            if all(self.items[b].index - self.items[a].index >= 3
                                   for a, b in zip(c, c[1:])))
        self.lookup = {c: i for i, c in enumerate(self.tuples)}
        self.q = 4*len(self.tuples)
        self.g = len(FRAMES)*self.q

    def _roles(self, q):
        if not 0 <= q < self.q:
            raise Refusal("Нет подходящей четвёрки")
        w, x, y, z = self.tuples[q//4]
        a, b, good, other = (w, y, x, z) if q % 4 < 2 else (x, z, y, w)
        return (a, b, good, other) if q % 2 == 0 else (a, b, other, good)

    def render(self, q, f):
        a, b, x, y = (self.items[i] for i in self._roles(q))
        intro, variant = FRAMES[f]
        if intro.startswith("О "):
            left, right = x.prep, y.prep
        else:
            left, right = x.nom, y.nom
        span = (f"между упоминаниями {a.gen} и {b.gen}" if not variant
                else f"после упоминания {a.gen}, но до упоминания {b.gen}")
        return f"{intro} {span} — {left} или {right}?"

    def locate(self, question):
        tokens = words(question)
        roles = tuple(self.look[t] for t in tokens if t in self.look)
        if len(roles) != 4:
            raise Refusal("Нужны четыре опоры")
        index = self.lookup.get(tuple(sorted(roles)))
        if index is None:
            raise Refusal("Неподходящий набор опор")
        for q in range(4*index, 4*index+4):
            if self._roles(q) == roles:
                return q
        raise Refusal("Требуется единственный ответ внутри интервала")

    def rank(self, question):
        q = self.locate(question)
        observed = words(question)
        # Match the entire introduction on a word boundary. No shifted retries.
        frames = [f for f, head in enumerate(FRAME_WORDS)
                  if observed[:len(head)] == head
                  and words(self.render(q, f)) == observed]
        if len(frames) != 1:
            raise Refusal("Формулировка не распознана однозначно")
        return q + self.q*((frames[0]-31*q) % len(FRAMES))

    def issue(self, m, shift):
        if not self.g or not 0 <= shift < DOMAIN:
            raise Refusal("Нет допустимого вопроса или сдвига")
        block, q = divmod((m+shift) % self.g, self.q)
        return self.render(q, (block+31*q) % len(FRAMES)), 1+q%2

    def encode(self, raw, shift, *, alpha=Fraction(1, 1000), known=False):
        m = message(raw)
        if known:
            if self.q < 676 or not 0 <= m < 676:
                raise Refusal("Для заранее известной пары не хватает опор или неверен формат")
        elif m+PREFIX >= price(self.g, alpha).messages:
            raise Refusal("Недостаточная ёмкость при заданном уровне")
        question, _ = self.issue(m, shift)
        text = self.source+" "+question
        if read(text, shift, alpha=alpha, known=known) != raw:
            raise Refusal("Самопроверка не прошла")
        return text

    def decode(self, question, shift, *, alpha=Fraction(1, 1000), known=False):
        if not 0 <= shift < DOMAIN:
            raise Refusal("Некорректный сдвиг")
        if known:
            if self.q < 676:
                raise Refusal("Недостаточно опор")
            return letters((self.locate(question)-shift) % self.q)
        if not self.g:
            raise Refusal("Нет допустимых вопросов")
        index = (self.rank(question)-shift+PREFIX) % self.g
        if index >= price(self.g, alpha).messages:
            raise Refusal("Нет метки")
        return payload(index-PREFIX)


@lru_cache(maxsize=4)
def prepare(source):
    return Book(source)


def read(text: str, shift: int, *, alpha=Fraction(1, 1000), known=False):
    """Read from a whole string, without an original or a supplied question."""
    if len(text) > 18000:
        raise Refusal("Слишком длинный текст")
    sep = tuple(re.finditer(r"(?<=[.!?…])\s+(?=\S)", text))
    if not sep or len(text) - sep[-1].end() > 1000:
        raise Refusal("Не найден последний вопрос")
    return prepare(text[:sep[-1].start()]).decode(
        text[sep[-1].end():], shift, alpha=alpha, known=known)
