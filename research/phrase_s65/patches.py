"""One-way local edits. No reader, key or score is visible in this module."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import re

from wassermark.wordcode import words
from wassermark.prose_variants import collect

from research.prose_model.syntax import distance


@dataclass(frozen=True)
class Patch:
    start: int
    end: int
    forms: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class Version:
    text: str
    seq: tuple[str, ...]
    edits: int
    changes: tuple[tuple[int, int], ...]


def sentences(text):
    """Retain the original spaces and line endings after sentence boundaries."""
    return [s for s in re.split(r"(?<=[.!?…])(?<=\S)(?=\s+\S)", text) if s]


def digits(text):
    return re.findall(r"\d+", text)


def cut(sentence, p):
    return sentence[p.start:p.end]


def valid(sentence, patch):
    before = cut(sentence, patch)
    return (0 <= patch.start < patch.end <= len(sentence)
            and not (patch.start and sentence[patch.start-1].isalnum())
            and not (patch.end < len(sentence) and sentence[patch.end].isalnum())
            and 0 < len(words(before)) <= 8
            and len(words(before)) < len(words(sentence))
            and 1 <= len(patch.forms) <= 3
            and len({tuple(words(s)) for s in (before, *patch.forms)}) == len(patch.forms)+1
            and all(0 < len(words(x)) <= 8 and digits(x) == digits(before)
                    and not re.search(r'[.!?…\n\r]', x) for x in patch.forms))


def manual(sentence, specs):
    if len(specs) > 5:
        raise ValueError("too many intervals")
    result = []
    for before, *after in specs:
        if sentence.count(before) != 1:
            raise ValueError(f"unique match required: {before!r}")
        i = sentence.index(before)
        patch = Patch(i, i+len(before), tuple(after), "editor")
        if not valid(sentence, patch):
            raise ValueError(f"invalid interval: {before!r}, {after!r}")
        result.append(patch)
    return sorted(result, key=lambda p: (p.start, p.end))


def render(sentence, items, changes):
    at, out = 0, []
    for i, j in changes:
        p = items[i]
        if p.start < at:
            raise ValueError("overlapping edits")
        out.extend((sentence[at:p.start], p.forms[j]))
        at = p.end
    return "".join(out) + sentence[at:]


def versions(sentence, items):
    """Source first. A prefix-free row makes concatenation injective."""
    base = tuple(words(sentence))
    result = [Version(sentence, base, 0, ())]
    for n in range(1, min(3, len(items))+1):
        for chosen in combinations(range(len(items)), n):
            if any(items[i].end > items[j].start for i,j in zip(chosen,chosen[1:])):
                continue
            for index in product(*(range(len(items[i].forms)) for i in chosen)):
                changes = tuple(zip(chosen, index))
                text = render(sentence, items, changes)
                seq = tuple(words(text))
                d = distance(base, seq)
                if (d and d <= 5 and 2*d <= max(len(seq), len(base))
                        and digits(text) == digits(sentence)):
                    result.append(Version(text, seq, d, changes))
    keep = []
    for v in sorted(result, key=lambda x: (x.edits, len(x.changes), x.changes)):
        if not any(w.seq[:len(v.seq)] == v.seq or v.seq[:len(w.seq)] == w.seq for w in keep):
            keep.append(v)
    return keep


# Never move a word inside a quotation or in a risky scope.
_BLOCK = re.compile(r'[«»“”"\[\]()]|://|\b(?:не|ни|нет|только|без|лишь|уже|ещ[её]|почти|ровно|'
                    r'якобы|едва|вряд|наверное|вероятно|вроде|примерно|будто|если|хотя|'
                    r'возможно|видимо|тоже|более|менее|именно|исключительно|даже)\b', re.I)
_SUBJ = r"(?:он|она|они|я|мы)"
_FRAME = (r"(?:в [12]\d{3} году|в детстве|с детства|в юности|в молодости|в школе|в институте|"
          r"в свободное время|после школы|после уроков|на каникулах|в то время|в то же время|"
          r"на следующий год|в том же году|в следующем году|в те годы|во время уч[её]бы|"
          r"после работы|по выходным|по будням|по вечерам|по утрам|каждый день|"
          r"по субботам|по воскресеньям|дома|здесь|там|тогда|потом|затем|позже|сначала|"
          r"вскоре|впоследствии|сейчас|теперь|однажды|весной|зимой|осенью|летом|иногда|часто|"
          r"через (?:год|месяц|неделю|два года|три года|четыре года|несколько лет))")
_MOVABLE = re.compile(
    rf"(?:(?P<t>{_FRAME}) (?P<s>{_SUBJ})|(?P<p>{_SUBJ}) (?P<u>{_FRAME})) (?P<v>[а-яё]+)\b", re.I)
_RU = re.compile(r"\b[а-яё]+\b", re.I)
_LX = [
    ("впервые", "в первый раз"), ("каждый день", "ежедневно"), ("каждую неделю", "еженедельно"),
    ("по вечерам", "вечерами"), ("по утрам", "утрами"),
    ("неподалёку от", "недалеко от"),
    ("год спустя", "через год", "спустя год"), ("месяц спустя", "через месяц", "спустя месяц"),
    ("неделю спустя", "через неделю", "спустя неделю"),
    ("с тех пор", "с того времени"), ("в те годы", "в те времена"),
    ("после этого", "затем", "потом"), ("сперва", "сначала", "вначале"),
    ("несколько лет спустя", "через несколько лет", "спустя несколько лет"),
    ("за пределами страны", "за границей"), ("своими руками", "собственноручно"),
    ("по сей день", "до сих пор"), ("однажды", "как-то раз"),
]
for phrase in ("два года", "три года", "четыре года", "пять лет", "десять лет"):
    _LX.append((phrase+" спустя", "через "+phrase, "спустя "+phrase))
for ending in ("", "а", "и"):
    _LX += [
        ("вернул"+({"":"ся","а":"ась","и":"ись"}[ending]),
         "возвратил"+({"":"ся","а":"ась","и":"ись"}[ending])),
        ("изготовил"+ending+" своими руками", "собственноручно изготовил"+ending),
        ("руководил"+ending+" работой", "возглавлял"+ending+" работу"),
        ("начал"+ending+" заниматься", "стал"+ending+" заниматься"),
        ("принимал"+ending+" участие", "участвовал"+ending),
        ("интересовал"+({"":"ся","а":"ась","и":"ись"}[ending])+" с детства",
         "с детства интересовал"+({"":"ся","а":"ась","и":"ись"}[ending])),
    ]


@lru_cache(maxsize=1)
def _morph():
    from pymorphy3 import MorphAnalyzer
    return MorphAnalyzer()


@lru_cache(maxsize=8192)
def _tag(word):
    return _morph().parse(word.lower())[0].tag


def _capitalize(s):
    return s[:1].upper() + s[1:]


def _patterns(s):
    for row in _LX:
        for form in row:
            for m in re.finditer(r"(?<![\w-])"+re.escape(form)+r"(?![\w-])", s, re.I):
                if m.start() and m.group() != form:
                    continue
                prev = s[:m.start()].lower().rstrip()
                tail = s[m.end():].lstrip()
                if prev.endswith(("вот", "каждый", "всё", "хоть", "наконец", "всего", "пару", "раз")):
                    continue
                if row[0] == "после этого" and (tail.startswith(("чтобы", "как")) or
                        (form == "после этого" and tail and _tag(tail.split()[0]).POS in ("NOUN","ADJF"))):
                    continue
                if row[0] in ("после этого", "сперва", "однажды") and prev and not prev.endswith((" и"," а",",")):
                    continue
                if row[0] == "впервые" and tail.startswith("в жизни"):
                    continue
                forms = tuple((_capitalize(x) if not m.start() else x) for x in row if x != form)
                yield Patch(*m.span(), forms, "local")
    m = _MOVABLE.match(s)
    if m and _tag(m["v"]).POS == "VERB":
        a, b = (m["t"],m["s"]) if m["t"] else (m["p"], m["u"])
        yield Patch(0, len(a)+1+len(b), (_capitalize(b.lower())+" "+a.lower(),), "adjunct")
    # Explicitly first person, present or future only. Russian may omit the
    # pronoun, kept for contrastive or coordinated subjects.
    m = re.match(rf"(?:(?P<t>{_FRAME}) )?(?:(?P<p>я) )?(?P<v>[а-яё]+)\b", s, re.I)
    if m and not re.search(r"[,;:]|\b(?:а|но|сам|сама|самой|один|одна|теперь)\b", s, re.I):
        tag = _tag(m["v"])
        if tag.POS == "VERB" and tag.person == "1per" and tag.number == "sing":
            v = m["v"].lower()
            a = m.start("p") if m["p"] else m.start("v")
            alt = v if m["p"] else "я "+v
            yield Patch(a, m.end("v"), (_capitalize(alt) if not a else alt,), "subject")
    # Use two imperfective parallel predicates, no extra conjunction or modal.
    toks = list(_RU.finditer(s))
    if (s.count(" и ") == 1 and not re.search(r"[,;:]|\b(?:или|а|но|пока|также|для|"
             r"когда|затем|позже|потом|сначала|после|чтобы|как|что|то|снова|уже)\b",s,re.I)):
        verbs = [(t,_tag(t.group())) for t in toks if _tag(t.group()).POS == "VERB"]
        if len(verbs) == 2:
            (v,a),(w,b) = verbs
            j = s.index(" и ")+1
            if (v.end() < j < w.start() == j+2 and len(words(s[v.end():j])) >= 1
                    and a.aspect == b.aspect == "impf"
                    and (a.tense,a.number,a.person,a.gender) == (b.tense,b.number,b.person,b.gender)
                    and a.mood == b.mood == "indc"):
                # Include the conjunction's preceding word to place the comma.
                last = next((t for t in toks if t.end() == j-1), None)
                if last:
                    yield Patch(last.start(), j+1, (last.group()+", а также",), "parallel")


def automatic(sentence):
    s = sentence.lstrip()
    if not s or _BLOCK.search(s):
        return []
    raw = [Patch(t.start,t.end,tuple(x for x in t.variants if x != s[t.start:t.end]),t.family)
           for t in collect(s)]
    raw += list(_patterns(s))
    merged = {}
    for p in raw:
        i = p.start,p.end
        forms, kind = merged.setdefault(i, ([],p.kind))
        for x in p.forms:
            if x not in forms and words(x) != words(cut(s,p)):
                forms.append(x)
    out = []
    # Prefer disjoint intervals, use overlapping proposals only for spare slots.
    pool = [Patch(a,b,tuple(forms[:3]),kind) for (a,b),(forms,kind) in merged.items()]
    for p in sorted(pool,key=lambda p:(-len(p.forms),p.start,p.end)):
        if valid(s,p) and not any(p.start < q.end and q.start < p.end for q in out):
            out.append(p)
    for p in pool:
        if valid(s,p) and p not in out:
            out.append(p)
    off = len(sentence)-len(s)
    return [Patch(p.start+off,p.end+off,p.forms,p.kind)
            for p in sorted(out[:5],key=lambda p:(p.start,p.end))]
