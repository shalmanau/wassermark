"""Global readback and a separately declared transfer bug sensitivity check."""
from __future__ import annotations

from collections import Counter
import json
import re
from unittest.mock import patch

from wassermark.wordcode import words
from .c_run import donors, from_grid, available
from .engine import PROFILES, Q, RAW, mass, ranks, read, shift, suffix, unrank
from .run import read as load, inputs
from . import transfer as tr


def corrected():
    # Keep the original result intact. The patch only exists during this
    # diagnostic and does not change sources or the public reader.
    expr = tr._FRAME.pattern.replace("(?P<sub>[а-яё]+)",
                                    "(?P<sub>он|она|они|я|мы|(?-i:[А-ЯЁ][а-яё]+))")
    return patch.object(tr,"_FRAME",re.compile(expr,tr._FRAME.flags))


def replay(doc,rows,edits,ordinal):
    _,text,seq,_ = doc
    path = unrank(rows,suffix(rows,len(words(text))//4),ordinal)
    at = start = 0
    pieces = []
    for sentence,items,v in zip(seq,edits,path,strict=True):
        for i,j in v.changes:
            p = items[i]
            assert at<=start+p.start
            pieces += [text[at:start+p.start],p.forms[j]]
            at = start+p.end
        start += len(sentence)
    pieces.append(text[at:])
    whole = "".join(pieces)
    assert whole=="".join(v.text for v in path)
    return whole


def mechanical(text,z,profile,counts):
    seq = words(text)
    for i,w in enumerate(seq):
        for name,insert in (("delete",[]),("replace",["пример" if w!="пример" else "объект"])):
            result = read(" ".join(seq[:i]+insert+seq[i+1:]),z,profile)
            key = "abstain" if result is None else "same" if result==(16,RAW) else "different"
            counts[profile,name][key] += 1


def run():
    docs = list(inputs())
    attempts,success,judged = 0,0,0
    counts = {(k,n):Counter() for k in ("one","agreed") for n in ("delete","replace")}
    changed = {}
    for item in load("c_results.json"):
        arm,d = item["arm"],item["id"]
        doc = docs[d-1]
        _,text,seq,p = doc
        if arm in ("T","T0"):
            rules = tr.train(donors(d,docs)) if arm=="T" else tr.Rules({},{})
            rows,_,edits = available(text,rules)
            with corrected():
                new,_,_ = available(text,rules)
                w = suffix(new,len(words(text))//4)
                h = ranks(new,w)
                changed[f"{arm}.{d}"] = [sum(w[0]),mass(h,[(0,Q["one"])])]
        else:
            rows,_,edits = from_grid(seq,p,arm)
        assert [len(row) for row in rows] == item["all"]["sentences"]
        for profile in PROFILES:
            for t in item["all"][profile]["trials"]:
                attempts += 1
                if not t["target"]:
                    continue
                whole = replay(doc,rows,edits,t["steps"]-1)
                z = shift(t["seed"])
                assert read(whole,z,profile)==(16,RAW)
                assert read("\n".join(whole.upper().split()),z,profile)==(16,RAW)
                success += 1
                if "text" in t:
                    judged += 1
                    assert whole==t["text"]
                    mechanical(whole,z,profile,counts)
    print(json.dumps({"attempts":attempts,"verified":success,"judged":judged,
                      "stress":{".".join(k):v for k,v in counts.items()},"diagnostic":changed},indent=2))


if __name__=="__main__":
    run()
