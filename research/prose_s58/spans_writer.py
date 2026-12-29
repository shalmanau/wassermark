"""Writer-only phrase preferences and the radius-two check for S58c development."""
from __future__ import annotations

from functools import lru_cache
import re

from . import spans as m
from .quotes import BAD_START, BAD_END


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=4096)
def _tag(word):
    return _morph().parse(word)[0].tag


STOP = BAD_END | frozenset("стал стала потом несколько совсем очень впервые снова можно одном следующем этого каждый все одной тоже больше больше всего пока лишь вместе где перед после во таким своим том первый другой самых самом такой первый новой целых чуть этого каждый раньше ещё уже".split())


class Phrases:
    """Language heuristics used only for choosing between admissible ranks."""
    def __init__(self, source):
        self.body = m.words(source)
        self.source = source
        n = len(self.body)
        self.matches = tuple(m.TOKEN.finditer(source))
        self.tags = [_tag(t) for t in self.body]
        self.breaks = [2]
        for x,y in zip(self.matches, self.matches[1:]):
            middle = source[x.end():y.start()]
            self.breaks.append(2 if m.END.search(middle) else int(not middle.isspace()))
        self.breaks.append(2)
        self.sentences = []
        current = 0
        for b in self.breaks:
            current += (b == 2)
            self.sentences.append(current)
        self.grades = {}
        for start in range(n):
            for length in m.LENGTHS:
                if start + length > n:
                    break
                score = self.grade(start, length)
                if score is not None:
                    self.grades[start, length] = score

    def grade(self, i, length):
        j = i + length
        if self.sentences[i] != self.sentences[j-1]:
            return
        fragment = self.source[self.matches[i].start():self.matches[j-1].end()]
        if not re.fullmatch(r"[а-яёА-ЯЁ0-9 ,:–—\-‐‑]+", fragment):
            return
        t = self.body
        tags = self.tags
        score = 0
        b1, b2 = self.breaks[i], self.breaks[j]
        if b1:
            score += (0, 7, 12)[b1]
        elif tags[i-1].POS in ("ADJF", "PREP", "PRTF", "NUMR") or t[i-1].isnumeric() or t[i-1] == "не":
            return
        elif tags[i-1].POS == "CONJ":
            score += 6
        if not b1 and tags[i].POS in ("PREP", "VERB", "NPRO"):
            score += 3
        if t[i] in BAD_START or tags[i].POS == "CONJ":
            score -= 16
        if t[i] in {"где","когда","что","которые","кто","который","которой","котором","чтобы","чем"}:
            score -= 6
        if b2:
            score += (0, 8, 13)[b2]
        elif (t[j-1] in STOP or tags[j-1].POS in
              ("ADJF", "PREP", "PRTF", "PRCL", "CONJ", "ADVB", "NUMR", "INTJ")
              or t[j-1].isnumeric()):
            return
        elif tags[j].POS == "CONJ":
            score += 6
        elif tags[j].POS == "PREP":
            score += 3
        elif tags[j-1].POS in ("VERB", "INFN") and tags[j].POS in ("NOUN", "INFN", "ADJF"):
            return
        elif tags[j].case in ("gent","gen1","gen2") and tags[j-1].POS == "NOUN":
            return
        if not b1 and tags[i].case in ("loct", "gent", "datv", "ablt"):
            score -= 15
        if not b1 and tags[i-1].POS == "VERB" and tags[i].POS in ("ADJF", "NOUN","NPRO"):
            score -= 6
        if not b1 and t[i-1].isnumeric():
            return
        if not b2 and tags[j-1].POS == "NPRO":
            score -= 8
        if not b2 and tags[j-1].POS == "VERB" and t[j] in {"в","к","о","об","за","на","из","для","с"}:
            score -= 6
        if not b2 and (t[j-1] in {"время","году","года","годы","вместе","рядом","лет"} or
                       tags[j].POS == "INFN"):
            score -= 4
        if not b1 and not b2:
            score -= 8
        verbs = sum(tag.POS == "VERB" for tag in tags[i:j])
        nouns = sum(tag.POS == "NOUN" for tag in tags[i:j])
        if not verbs or not nouns:
            return
        # A finite verb in every clause kept across an internal comma.
        breaks = [i] + [k for k in range(i+1, j) if self.breaks[k]] + [j]
        if len(breaks) > 2 and any(
                not any(tag.POS == "VERB" for tag in tags[start:stop])
                for start, stop in zip(breaks, breaks[1:])):
            return
        if not b1 and tags[i].POS in ("ADJF", "NOUN") and tags[i].case not in ("nomn", "accs"):
            score -= 6
        if not b1 and tags[i].POS not in ("NPRO","PREP", "VERB", "NOUN", "ADJF"):
            score -= 4
        if any(tag.POS == "NPRO" or (tag.POS == "NOUN" and tag.case == "nomn")
               for tag in tags[i:j]):
            score += 4
        score += 9*bool(verbs) + 2*min(3,nouns)
        score -= max(0, length-9)
        score -= 4*(t[i] in {"его","её","ей","ему","него","неё","ним","ними","там","их"})
        return score

    def pair_score(self, positions):
        a,b = positions
        if a not in self.grades or b not in self.grades:
            return
        if self.sentences[a[0]] == self.sentences[b[0]]:
            return
        x,y = self.grades[a], self.grades[b]
        return min(x,y), x+y, int(a < b)


class Writer:
    def __init__(self, source, alpha=m.ALPHA):
        if not source or len(source) > 14500 or source.rstrip()[-1] not in ".!?…":
            raise m.Refusal("Нужно законченное предложение")
        self.source = source
        self.alpha = alpha
        self.cap = m.space(len(m.words(source)), alpha)
        self.phrases = Phrases(source)

    def candidates(self, index, shift):
        if not isinstance(shift, int) or not 0 <= shift < m.DOMAIN:
            raise m.Refusal("Неверный сдвиг")
        for u in self.cap.labels(index):
            r = (u+shift) % self.cap.g
            pos, frame = self.cap.unrank(r)
            quality = self.phrases.pair_score(pos)
            if quality is None:
                continue
            yield quality, -u, r, pos, frame

    def best(self, index, shift):
        for quality, minus_u, r, pos, frame in sorted(self.candidates(index, shift), reverse=True):
            query = m.render(self.source, pos, frame, self.phrases.matches)
            try:
                if m.rank_question(self.phrases.body, query, self.cap, 2) != r:
                    continue
            except m.Refusal:
                continue
            return query, quality, pos
        raise m.Refusal("Нет однозначной пары отрывков с гарантией")

    def encode(self, raw, shift):
        query, _, _ = self.best(m.message(raw), shift)
        text = self.source + " " + query
        if m.read(text, shift, alpha=self.alpha) != raw:
            raise m.Refusal("Самопроверка не прошла")
        return text
