"""Public, deterministic sentence cuts: no key, marker, model labels or prior scores."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


WORD=re.compile('[а-яё]+|[a-z]+',re.I)
END=re.compile(r"""[.!?]+["'’”»*\)\]]*(?=\s|$)""")
SHORT=re.compile(r"""(?i)(?:\b(?:e\.g|i\.e|etc|mr|mrs|ms|dr|prof|т\.д|т\.е|гг|г|рис|см|[a-zа-яё])\.|(?:^|\n)[ \t]*[0-9]+\.)$""")
HEADER=re.compile(r"""(?m)^[ \t]*(?:[-+*•][ \t]+|\d+[.)][ \t]+|\#{1,6}[ \t]+|\*\*[^*\n]{1,60}\*\*:?)""")
ARGUMENT=re.compile(r"""(?i)\b(?:because|since|due to|as a result|by means of|explains?|causes?|leads? to|depends? on|потому|поскольку|благодаря|из[- ]за|связано|обусловлен\w*|причин\w*|приводит|позволяет|зависит|если)\b""")
VERDICT=re.compile(r"""(?i)\b(?:thus|hence|therefore|so|consequently|in conclusion|it follows|итак|поэтому|значит|следовательно|таким образом|в итоге|отсюда|получается)\b""")
OP=re.compile(r"""(?:\d\s*[-+*/×÷=<>:−≈]\s*\d|\\(?:times|frac|div|approx)\b|\d\s*(?:plus|minus|divided by|multiplied by|плюс|минус|разделить|умножить)\s*\d)""",re.I)
STOP=frozenset(Path(__file__).with_name('words.txt').read_text().lower().replace('ё','е').split()) | frozenset(
    'почему зачем какой какая какие какого которых которых чем будет можно нельзя как объясни объясните справка explain describe give does could tell why what would notes'.split())
MIN_WORDS=32
CAP=6


def vocabulary(text):
    return [w.lower().replace('ё','е') for w in WORD.findall(text)]


def anchors(tokens):
    return {w[:4] for w in tokens if len(w)>=4 and w not in STOP}


def ends(text):
    """Do not cut at section numbers, initials or common abbreviations."""
    for m in END.finditer(text):
        if SHORT.search(text[:m.start()+1]):
            continue
        yield m.end()


@dataclass(frozen=True)
class Prefix:
    end:int
    sentences:int
    words:int
    covered:int
    cause:int
    calc:int
    verdict:int
    risk:int

    @property
    def score(self):
        return self.covered + 2*self.cause + 2*self.calc + self.verdict - self.sentences - self.risk


def options(prompt,text):
    source=set(vocabulary(prompt))
    targets=anchors(source)
    numbers=bool(re.search(r'\d',prompt))
    k=count=cost=0
    cause=calc=verdict=False
    matched=set()
    used=set()
    for i,end in enumerate(ends(text),1):
        if i>CAP:
            break
        fragment=text[k:end]
        k=end
        raw=WORD.findall(fragment)
        tokens=vocabulary(fragment)
        n=len(tokens)
        count+=n
        matched.update(anchors(tokens)&targets)
        unknown=any(w[0].isupper() and len(w)>=2 and t not in source and t not in used
                    for w,t in zip(raw[1:],tokens[1:],strict=True))
        used.update(tokens)
        arithmetic=bool(OP.search(fragment))
        risk_number=bool(not numbers and not arithmetic and re.search(r'\d',fragment))
        cost+=int(unknown)+int(risk_number)+2*int(bool(HEADER.search(fragment)))
        cause=cause or bool(ARGUMENT.search(fragment))
        calc=calc or arithmetic
        verdict=verdict or bool(VERDICT.search(fragment))
        yield Prefix(end,i,count,len(matched),int(cause),int(calc),int(verdict),cost)


def cuts(prompt,text):
    prefixes=list(options(prompt,text))
    valid=[p for p in prefixes if p.sentences>=2 and p.words>=MIN_WORDS]
    # max's stable tie decision is the earliest boundary on equal evidence.
    best=max(valid,key=lambda p:p.score) if valid else None
    return {'full':text, 'three':text[:prefixes[2].end] if len(prefixes)>=3 else text,
            'finish':text[:best.end] if best else text}
