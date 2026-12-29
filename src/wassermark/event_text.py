"""Public English/Russian rendering and key-independent event extraction for S23."""
from functools import lru_cache
import re
from .entities import normalize,vocabulary as original
from .event_code import EventCode,Q

_EXTRA=(
    dict(en="Nolan",ru="Нолан",form="Нолан",
         aliases="nolan нолан нолана нолану ноланом нолане".split()),
    dict(en="Murmansk",ru="Мурманск",form="Мурманска",
         aliases="murmansk мурманск мурманска мурманску мурманском мурманске".split()),
    dict(en="flashlight",ru="фонарик",form="фонарик",
         aliases=("flashlight flashlights фонарик фонарика фонарику фонариком фонарике "
                  "фонарики фонариков фонарикам фонариками фонариках").split()))
_WORD=re.compile(r"[^\W\d_]+")
_SENTENCE=re.compile(r"[.?!;。！？；]+|\n\s*\n")
_JOIN=re.compile(r"\b(?:and|while|whereas|but|а|и|тогда как|в то время как|зато)\b")


@lru_cache(maxsize=1)
def vocabulary():
    return tuple(tuple([*v,item]) for v,item in zip(original(),_EXTRA,strict=True))


@lru_cache(maxsize=1)
def aliases():
    result={}
    for a,catalogue in enumerate(vocabulary()):
        if len(catalogue)!=Q:
            raise ValueError("Incorrect event vocabulary length")
        for i,entry in enumerate(catalogue):
            for form in entry["aliases"]:
                t=normalize(form)
                if result.setdefault(t,(a,i))!=(a,i):
                    raise ValueError(f"Ambiguous entity {t}")
    return result


def terms(events,lang="en",*,dictionary=None):
    if lang not in ("en","ru"):
        raise ValueError("Choose en or ru")
    col="en" if lang=="en" else "form"
    table=vocabulary() if dictionary is None else dictionary
    return tuple(tuple(table[a][x][col] if x is not None else None
                       for a,x in enumerate(row)) for row in events)


def article(x):
    return ("an " if x[0] in "aeio" or x=="umbrella" else "a ")+x


def render(events,lang="en",*,dictionary=None):
    """An invented example, never a transformation of a stated real purchase."""
    phrases=[]
    for j,(who,where,what) in enumerate(terms(events,lang,dictionary=dictionary)):
        if lang=="ru":
            name=who or "Покупатель"
            origin=f" из {where}" if where else " из другого города"
            verb=("заказывает","выбирает","хочет купить","покупает")[j%4]
            phrases.append(f"{name}{origin} {verb} {what or 'подарок'}.")
        else:
            name=who or "A customer"
            origin=f" from {where}" if where else " from another city"
            verb=("orders","chooses","wants to buy","buys")[j%4]
            item=article(what) if what else "a gift"
            phrases.append(f"{name}{origin} {verb} {item}.")
    if lang=="ru":
        head="Представим отдел выдачи заказов."
        tail=("Чтобы не перепутать посылки, проверяем по каждой записи, кто откуда и что выбрал. "
              "Одного совпадения общего числа покупок недостаточно.")
    else:
        head="Imagine a collection of orders at a shop."
        tail=("To avoid a mix-up, check each customer's name and city against the item ordered. "
              "Counting the parcels alone cannot tell you whether the contents are right.")
    return " ".join((head,*phrases,tail))


def _mentions(text,source):
    return [source[w] for w in _WORD.findall(text) if w in source]


def _single(hits):
    columns=[set(),set(),set()]
    for a,x in hits:
        columns[a].add(x)
    return tuple(next(iter(part)) if len(part)==1 else None for part in columns)


def _events(part,source):
    values=_mentions(part,source)
    if not values:
        return
    if len(set(values))<=3:
        yield _single(values)
        return
    # In a long unpunctuated passage a repeated complete role pattern suffices.
    pattern=[a for a,_ in values[:3]]
    if (len(values)%3==0 and set(pattern)=={0,1,2} and
            all(a==pattern[j%3] for j,(a,x) in enumerate(values))):
        for j in range(0,len(values),3):
            yield _single(values[j:j+3])
        return
    # Only split coordinated clauses when their visible contents require it.
    parts=[h for s in _JOIN.split(part) if (h:=_mentions(s,source))]
    if len(parts)>1 and sum(len({a for a,_ in g})>=2 for g in parts)>=1:
        for group in parts:
            yield _single(group)
    else:
        yield _single(values)


def extract(text,*,lexicon=None):
    if not isinstance(text,str):
        raise TypeError("Provide plain text")
    source=aliases() if lexicon is None else lexicon
    return tuple(row for s in _SENTENCE.split(normalize(text))
                 for row in _events(s,source) if any(x is not None for x in row))


class EventText(EventCode):
    def write(self,data=None,*,lang="ru",n=None):
        if self.version in ("plus","insert"):
            from .event_extra import render as extended_render
            return extended_render(self.encode(data,n=n),lang)
        return render(self.encode(data,n=n),lang)

    def detect(self,text,*,alpha=.001):
        if self.version in ("plus","insert"):
            from .event_extra import extract as extended_extract
            return self.read(extended_extract(text),alpha=alpha)
        return self.read(extract(text),alpha=alpha)
