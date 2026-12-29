"""One public bilingual lookup. The key is used only after the choice of evidence."""
from __future__ import annotations

from itertools import combinations
import re
from . import pair,align,flex
from wassermark import grammar_structure as gs,grammar_verb as gv

MODES=("flex","cuts","order","minilm")
PUNCT=re.compile(r"[.!?…;。！？；．]")
ORDERS={"en":("0126345","1263450","5126340"),
        "ru":("0126345","1206345","5012634")}
VALID={lang:{tuple(int(line[i]) for i in which)
             for line in lines for k in (5,6,7)
             for which in combinations(range(7),k)} for lang,lines in ORDERS.items()}


def restrict(words,spans,cuts,mode):
    if mode=="cuts":
        return tuple(s for s in spans if not any(s.start<k<=s.end for k in cuts))
    if mode!="order":
        raise ValueError(f"Unknown strategy {mode!r}")
    roles=[None if (v:=align.term(w)) is None else v[1] for w in words]
    return tuple(s for s in spans
                 if tuple(i for i in roles[s.start:s.end+1] if i is not None) in VALID[s.lang])


def prepare(text,mode="order",encoder=None):
    if mode in ("flex","minilm"):
        return flex.prepare(text,mode,encoder)
    normalized=gs.normalize(text)
    tokens=list(gv.ge._WORD.finditer(normalized))
    words=[m.group() for m in tokens]
    cuts={j for j in range(1,len(tokens))
          if PUNCT.search(normalized,tokens[j-1].end(),tokens[j].start())} if mode=="cuts" else set()
    spans=restrict(words,align.intervals(words),cuts,mode)
    answer,reason=flex.public_choice(words,spans,"flex")
    if reason=="fallback":
        return pair.prepare(text)
    if answer is None:
        return pair.Prepared(None,reason,0,0)
    return pair.Prepared(" ".join(words[answer.start:answer.end+1]),mode,0,0)


def detect(reader,text,*,alpha=.001,mode="order",encoder=None):
    request=prepare(text,mode,encoder)
    return request,reader.detect(request.text,alpha=alpha) if request.text is not None else None
