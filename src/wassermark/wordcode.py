"""Blind word-choice channel. Decoding consumes just the lexical projection.

No message registry, formatting data, user prompt or generator is ever read.
The offset is sampled independently of all inputs when the key is created.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import secrets

import numpy as np

from .live_mark import MarkError, material

# A uniform offset makes the probability exact conditional on any fixed,
# unmarked input before a fresh key is drawn, regardless of word frequencies.
MODULUS = 4093
MARKS = 8
VALUES = 16
ALPHA = (MARKS + VALUES) / MODULUS
MIN_WORDS = 8
_PATTERN = re.compile(r'[а-я]+|[a-z]+')


def words(text):
    """Case, ё/е, punctuation, spacing, digits and layout carry no data."""
    return _PATTERN.findall(text.lower().replace('ё','е'))


def lexical_text(text):
    return ' '.join(words(text))


@dataclass(frozen=True)
class Option:
    text: str
    cost: float


@dataclass(frozen=True)
class Choice:
    start: int
    end: int
    options: tuple[Option, ...]


def trellis(groups, targets, modulus=MODULUS):
    """Cheapest path to the specified residues. No Cartesian enumeration."""
    if not groups:
        return None
    d = np.full(modulus, np.inf)
    d[0] = 0.
    parents = []
    for group in groups:
        if not group or len(group) >= 65535:
            raise ValueError('bad choice count')
        best = np.full(modulus, np.inf)
        parent = np.zeros(modulus, np.uint16)
        for j,(shift,price) in enumerate(group):
            if price < 0 or not np.isfinite(price):
                raise ValueError('bad option cost')
            nxt = np.roll(d, int(shift)) + price
            change = nxt < best
            best[change] = nxt[change]
            parent[change] = j
        parents.append(parent)
        d = best
    ix = min(targets,key=lambda i:d[i])
    if not np.isfinite(d[ix]):
        return None
    out = []
    for group,parent in zip(groups[::-1], parents[::-1], strict=True):
        j = int(parent[ix])
        out.append(j)
        ix = (ix - group[j][0]) % modulus
    if ix:
        raise ArithmeticError('broken path')
    return out[::-1]


class WordCode:
    def __init__(self, weights_key, offset):
        if not 0 <= offset < MODULUS:
            raise ValueError('offset out of range')
        self.key = weights_key
        self.offset = offset

    @classmethod
    def load(cls, root):
        root = Path(root)
        key = material(root/'vocabulary-v1.wmkey',32)
        path = root/'residue-v1.wmkey'
        if not path.exists():
            with path.open('xb') as f:
                path.chmod(0o600)
                f.write(secrets.randbelow(MODULUS).to_bytes(2,'little'))
        return cls(key,int.from_bytes(material(path,2),'little'))

    def weight(self, text):
        return sum(int.from_bytes(hashlib.blake2b(w.encode(), key=self.key, digest_size=8).digest(),
                                  'little') for w in words(text)) % MODULUS

    def detect(self, text):
        n = len(words(text))
        v = (self.weight(text) + self.offset) % MODULUS
        ok = n >= MIN_WORDS and v < MARKS+VALUES
        return dict(channel='words', detected=ok, count=n, number=v-MARKS if ok and v>=MARKS else None,
                    nominal=ALPHA)

    def mark(self, text, slots, number=None):
        """Each variable span is a choice among supplied ordinary paraphrases."""
        if number is not None and (type(number) is not int or number not in range(VALUES)):
            raise MarkError('Нужно целое число от 0 до 15.')
        if len(words(text)) < MIN_WORDS:
            raise MarkError('Для передачи нужно хотя бы восемь слов.')
        accept = list(range(MARKS)) if number is None else [number+MARKS]
        initial = (self.weight(text)+self.offset) % MODULUS
        if initial in accept:
            return text, self.detect(text)
        spans = []
        prev = 0
        for slot in slots:
            if not prev <= slot.start < slot.end <= len(text):
                raise ValueError('overlapping or invalid rewrite spans')
            prev = slot.end
            src = text[slot.start:slot.end]
            if not any(o.text==src for o in slot.options):
                raise ValueError('missing original')
            ref = self.weight(src)
            spans.append([((self.weight(o.text)-ref)%MODULUS,o.cost) for o in slot.options])
        path = trellis(spans,[(v-initial)%MODULUS for v in accept])
        if path is None:
            raise MarkError('Не хватило равноценных формулировок. Текст оставлен без метки.')
        out = text
        for s,j in zip(slots[::-1],path[::-1],strict=True):
            out = out[:s.start]+s.options[j].text+out[s.end:]
        decoded=self.detect(out)
        if not decoded['detected'] or decoded['number']!=number:
            raise MarkError('При проверке слова изменились. Текст оставлен без метки.')
        return out, decoded


def example():
    """Disclosed editorial alternatives for the offline, reproducible example."""
    clauses=[
        ('Ночью','В ночное время','После заката'),
        (' Луна',),
        (' кажется',' выглядит',' нередко кажется'),
        (' яркой.', ' очень яркой.'),
        (' На самом деле', ' В действительности', ' Однако'),
        (' мы видим', ' наши глаза воспринимают', ' мы наблюдаем'),
        (' отражённый свет Солнца.', ' отражённый солнечный свет.', ' солнечный свет, отражённый Луной.'),
        (' Когда', ' Пока', ' По мере того как'),
        (' Луна движется', ' Луна проходит свой путь', ' Луна перемещается'),
        (' вокруг Земли,', ' по орбите вокруг Земли,'),
        (' с Земли', ' с нашей планеты', ' нам'),
        (' видна', ' становится видна'),
        (' разная часть', ' разная доля'),
        (' её освещённой поверхности.', ' освещённой стороны Луны.'),
        (' Поэтому', ' Именно поэтому', ' Вот почему'),
        (' меняются фазы Луны.', ' лунные фазы сменяют друг друга.', ' фазы Луны сменяют одна другую.'),
    ]
    text = ''
    slots = []
    for choices in clauses:
        if len(choices)>1:
            slots.append(Choice(len(text),len(text)+len(choices[0]),
                                tuple(Option(c,float(i>0)) for i,c in enumerate(choices))))
        text+=choices[0]
    return text,slots


def alternatives(text):
    """Use only alternatives backed by an explicit paraphrase lattice."""
    s, slots = example()
    if s == text:
        return slots
    try:
        from .lexical import lexical_slots
    except ImportError:
        return []
    return [Choice(v.start, v.end, tuple(Option(c,float(cost)) for c,cost in zip(v.choices,v.costs,strict=True)))
            for v in lexical_slots(text)]


class Prose:
    """One unsigned presence signal and an independent two-sided payload signal."""

    def __init__(self, models, root):
        from .prose_token import ProseToken
        from .projected_race import ProjectedRace
        self.code = WordCode.load(root)
        tokenizer = ProseToken(Path(models)/'Qwen3-0.6B', method='unigram', seed=0).tok
        self.presence = ProjectedRace(tokenizer, material(Path(root)/'presence-v1.wmkey',32))
        self.data = ProjectedRace(tokenizer, material(Path(root)/'binary-v1.wmkey',32))

    def reader(self, number):
        if number is not None and (type(number) is not int or number not in (0,1)):
            raise MarkError('Для обычного ответа доступен один бит или метка без данных.')
        return self.presence if number is None else self.data

    def detect(self,text):
        from scipy.special import gammaincc
        result = self.code.detect(text)
        if result['detected']:
            result['rule'] = 'phrases'
            return result
        marker = self.presence.detect(text)
        message = self.data.detect(text)
        n = marker['units']
        one = float(gammaincc(n,marker['s1'])) if n and result['count']>=MIN_WORDS else 1.
        presence = one <= message['p']
        p = min(1.,ALPHA + 2*min(one,message['p']))
        return dict(channel='tokens', detected=p<=.01, count=result['count'], units=n,
                    rule='presence' if presence else 'binary',
                    number=message['guess'] if p<=.01 and not presence else None, p=p, alpha=.01)

    def embed(self,text,number,*,allow_unmodified=False):
        if allow_unmodified:
            found=self.detect(text)
            if found['detected'] and found['number']==number:
                return text,found
        return self.code.mark(text,alternatives(text),number)
