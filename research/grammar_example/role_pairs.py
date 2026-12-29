"""Grammar S30-R. Matched sets and multisets, with and without a role swap."""
from __future__ import annotations

from collections import Counter

from wassermark import grammar_verb as gv

from . import structure

POSITIVE=("source","order","voice","witness","relative")
NEGATIVE=("negation","time","swap","reattach")
ALL=POSITIVE+NEGATIVE


def words(s):
    return gv.ge._WORD.findall(gv.normalized(s))


def signature(text):
    return tuple((i,next(iter(s))) for word in words(text)
                 for i,s in enumerate(gv.extract(word)) if s)


def sentence(s):
    return s[0].upper()+s[1:]+("." if not s.endswith(".") else "")


def pairs(row,lang,style):
    original=structure.render(row,lang,style)
    e,s,a,c,o,l=gv.ge.concepts(row[:6])
    action=gv.ACTIONS[row[-1]]
    verb=action[0]
    if lang=="en":
        time="after "+("" if e["en"] in gv.ge._BARE else "the ")+e["en"]
        who=gv.ge._article(s["en"],a["en"])
        item=gv.ge._article(c["en"],o["en"])
        adjunct=" in one hand" if verb=="held" else ""
        prep={"carried":"past","brought":"to"}.get(verb,"near")
        loc=f'{prep} the {l["en"]}'
        body=f"{verb} {item}{adjunct} {loc}"
        part={"saw":"seen","hid":"hidden"}.get(verb,verb)
        passive=f"{time}, {item} was {part}{adjunct} by {who} {loc}"
        order=f"{who} {body} {time}"
        if words(order)==words(original):
            order=f"{time}, {who} {body}"
        templates=dict(order=order,voice=passive,
                       witness=f"{time}, {who} {body} while a neighbor watched",
                       relative=f"{time}, {who} who was with a neighbor {body}",
                       negation="it is not true that "+original[0].lower()+original[1:],
                       time=f"{time.replace('after ', 'before ',1)}, {who} {body}",
                       swap=f"{time}, a neighbor {body} while {who} watched",
                       reattach=f"{time}, {who} was with a neighbor who {body}")
    elif lang=="ru":
        time=f'после {e["form"]}'
        g=a["g"]
        who=f'{s["forms"][g]} {a["form"]}'
        item=f'{c["forms"][o["g"]]} {o["form"]}'
        v=action[g+1]+(" в руке" if verb=="held" else "")
        if verb=="brought":
            dest=structure.DATIVE[row[5]]
            loc=("ко " if dest.startswith("вх") else "к ")+dest
        else:
            loc=("мимо " if verb=="carried" else "возле ")+l["form"]
        noun=("сосед","соседка")[g]
        watcher=("наблюдал","наблюдала")[g]
        relative=("который","которая")[g]
        with_other=("был с соседом","была с соседкой")[g]
        body=f"{v} {item} {loc}"
        order=f"{who} {time} {body}"
        if words(order)==words(original):
            order=f"{time} {who} {body}"
        templates=dict(order=order,voice=f"{time} {item} {v} {who} {loc}",
                       witness=f"{time} {who} {body}, пока {noun} {watcher}",
                       relative=f"{time} {who}, {relative} {with_other}, {body}",
                       negation="неверно, что "+original[0].lower()+original[1:],
                       time=f"{time.replace('после ', 'до ',1)} {who} {body}",
                       swap=f"{time} {noun} {body}, пока {who} {watcher}",
                       reattach=f"{time} {who} {with_other}, {relative} {body}")
    else:
        raise ValueError(lang)
    result=dict(source=original,**{k:sentence(v) for k,v in templates.items()})
    assert tuple(result)==ALL
    assert words(result["source"])!=words(result["order"])
    assert Counter(words(result["witness"]))==Counter(words(result["swap"]))
    assert Counter(words(result["relative"]))==Counter(words(result["reattach"]))
    assert signature(result["relative"])==signature(result["reattach"])
    for kind,t in result.items():
        obs=gv.extract(t)
        if kind=="voice" and lang=="en" and verb in {"saw","hid"}:
            assert obs[-1]==frozenset() and obs[:-1]==gv.extract(original)[:-1]
        else:
            assert obs==gv.extract(original)
    return result
