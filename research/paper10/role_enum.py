"""Finite check on pure role strings. No prose, hidden numbering, scores or model."""
from collections import Counter
import itertools
from pathlib import Path
import argparse

from . import ordered,align,flex
from wassermark import grammar_verb as gv


def labels():
    table={}
    for word in itertools.chain(gv.ge._load()[1],gv._lookup()):
        hit=align.term(word)
        if hit is not None:
            table.setdefault(hit,word)
    return table


def instance(table,layout,pattern,kind):
    words=[]
    owner=[]
    sequence=[]
    for lang in (("en","ru") if layout&4 else ("ru","en")):
        j=int(lang=="en")
        for is_foil in (((layout>>j)&1),1-((layout>>j)&1)):
            template=pattern[2*j+is_foil]
            cells=[]
            for role in map(int,template):
                if not is_foil and kind=="partial" and role==(1 if j else 3):
                    continue
                value=0 if role in (2,4) or not is_foil else j+1
                if kind=="conflict" and not is_foil and j and role==1:
                    value=3
                token=table[lang,role,value]
                words.append(token)
                owner.append((lang,is_foil))
                cells.append(str(role))
            sequence.append([lang,"foil" if is_foil else "target","".join(cells)])
    return words,owner,sequence


def check():
    table=labels()
    summary={}
    examples={}
    for kind in ("normal","partial","conflict"):
        count=Counter()
        for pattern in itertools.product(ordered.ORDERS["ru"],ordered.ORDERS["ru"],
                                         ordered.ORDERS["en"],ordered.ORDERS["en"]):
            for layout in range(8):
                words,owner,sequence=instance(table,layout,pattern,kind)
                spans=ordered.restrict(words,align.intervals(words),set(),"order")
                candidates=sum((flex.maximal(spans,l) for l in ("ru","en")),())
                crosses=[s for s in candidates if len(set(owner[s.start:s.end+1]))>1]
                chosen,reason=flex.public_choice(words,spans,"flex")
                if chosen is None:
                    result=reason
                else:
                    subset=set(owner[chosen.start:chosen.end+1])
                    if len(subset)>1:
                        result="mixed"
                    else:
                        result="foil" if next(iter(subset))[1] else "target"
                count["total"]+=1
                count[result]+=1
                if crosses:
                    count["any_mixed_window"]+=1
                goal="span_conflict" if kind=="conflict" else "target"
                if result!=goal or crosses:
                    key=kind+"_"+result
                    if key not in examples:
                        examples[key]=dict(order=sequence,
                                           crossing=[list(s.fields) for s in crosses],
                                           selected=None if chosen is None else list(chosen.fields))
        assert count["total"]==648
        summary[kind]=count
    return dict(summary=summary,examples=examples)


if __name__=="__main__":
    from . import audit
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    data=check()
    print(data["summary"])
    audit.write(parser.parse_args().out,data)
