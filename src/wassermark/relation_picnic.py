"""S19b. A second game's vocabulary and a common text-only selector.

Only the winning domain is evaluated. Never select a theme by trying keys.
"""
from __future__ import annotations

from functools import lru_cache
import re
import unicodedata

from . import relation_payload as source

OBJECTS = ("umbrella","apple","key","cup","ball","candle","scarf","bottle","book","basket")
_FORMS = tuple(map(re.compile,(
    r"umbrellas?|parasols?|(?:regen|sonnen)?schirm(?:e|en|s)?|зонт(?:ик)?\w*",
    r"apples?|[aä]pfel\w*|яблок\w*|яблочк\w*",
    r"keys?|schlüssel\w*|ключ(?:и|ик\w*|ом|а|ей|ам|у|е|ами|ах)?",
    r"cups?|mugs?|tasse\w*|becher\w*|чаш(?:к|ек)\w*|круж(?:к|ек)\w*",
    r"balls?|spielball\w*|ball(?:s|es)?|bälle\w*|мяч\w*|шар(?:ик\w*|ом|е|а|ы|у|ами|ов)?",
    r"candles?|kerze\w*|свеч\w*",
    r"scar(?:f|ves)|schal(?:s|e|en)?|шарф\w*",
    r"bottles?|flasche\w*|бутыл\w*",
    r"books?|buch(?:s|es)?|bücher\w*|книг\w*|книж\w*",
    r"baskets?|korb(?:s|es)?|körb\w*|корзин\w*",
)))


@lru_cache(maxsize=16384)
def _word(token):
    existing = source._entity(token)
    if existing is not None:
        return "zzplain" if existing[0]==3 else token
    choices = [i for i,p in enumerate(_FORMS) if p.fullmatch(token)]
    return source.MUSIC[choices[0]] if len(choices)==1 else token


def recode(text):
    """Change one public set of aliases. Keep token positions and boundaries."""
    normalized = unicodedata.normalize("NFKC",text).casefold().replace("ё","е")
    return source._WORD.sub(lambda match:_word(match.group(0)),normalized)


def choose(text):
    other = recode(text)
    a = len(source.extract_graph(text)[2])
    b = len(source.extract_graph(other)[2])
    if a==b:
        return None,None
    return ("concert",text) if a>b else ("picnic",other)


def joint_cost(text):
    """Conservative price at an unmarked, fixed input, without using any key."""
    _,selected = choose(text)
    return 0. if selected is None else source.structural_cost(selected)


def render_picnic(assignment):
    n = len(assignment[0])
    _,envelopes,_,_ = source.render(assignment).split("\n\n")
    intro = ("The labels have fallen off the pictures at our library's animal picnic exhibition. "
             "Each child sent one drawing from a different city. "
             "Every animal has brought a different object to the picnic. ")
    if n==10:
        intro += "Each frame is a different colour, too. "
    intro += "Can you help us put the labels back before the doors open?"
    scenes = (
        "In the first picture, the {a} is looking at the {o}.",
        "The {a} looks quite proud of its {o}.",
        "Look for the {a} with the {o}.",
        "The {a} has brought {item} to the picnic.",
        "You can see the {a} examining the {o}.",
        "The {a} has put the {o} on the grass.",
        "Our {a} is sitting next to the {o}.",
        "The {a} has decided to bring {item} along.",
    ) if n==8 else (
        "In the picture with the {c} frame, the {a} is looking at the {o}.",
        "The {a} looks quite proud of its {o} in that {c} frame.",
        "We chose {border} for the {a} with the {o}.",
        "Inside the {c} border you can see the {a} examining the {o}.",
        "The {a} has brought {item} to the picnic, and the frame is {c}.",
        "The {c} frame belongs to the {a} sitting next to the {o}.",
        "Look for the {a} and its {o} in the picture framed in {c}.",
        "The {a} is guarding the {o} in the drawing with {border}.",
        "There is {item} beside the {a} in the picture with the {c} frame.",
        "Finally, {border} sets off the picture of the {a} with the {o}.",
    )
    order = (6,0,4,7,3,1,5,2) if n==8 else (6,0,9,4,8,7,1,5,2,3)
    right = []
    for j,i in enumerate(order):
        a = source.ANIMALS[i]
        o = OBJECTS[assignment[2][i]]
        c = source.COLORS[assignment[3][i]] if n==10 else ""
        right.append(scenes[j].format(a=a,o=o,item=source._article(o),c=c,
                                      border=source._article(c+" frame")))
    end = "Who drew the picture with the umbrella, and which city did it come from?"
    if n==10:
        end += " What colour is its frame?"
    notes = "Here are the curator's notes from a walk around the room. "+" ".join(right)
    return "\n\n".join((intro,envelopes,notes,end))


class JointGame(source.RelationGame):
    """Same key and data mapping. The theme is never supplied at decoding."""

    def encode(self,value=None,*,animals=10,theme="picnic"):
        if theme=="concert":
            return super().encode(value,animals=animals)
        if theme=="picnic":
            return render_picnic(self.assignment(value,animals=animals))
        raise ValueError("the available themes are concert and picnic")

    def decode(self,text,*,alpha=.001,soft=False):
        _,selected = choose(text)
        if selected is None:
            return source.RelationRead(False,None,1.,"theme",0,0,None)
        return super().decode(selected,alpha=alpha,soft=soft)
