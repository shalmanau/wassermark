import os
import math

import numpy as np
import pytest

from wassermark.visible_race import (
    EventProjector, MASK, MODES, VisibleSampler, _clock, compete_visible, organize)

A = ((-1,0),1)
B = ((1,0),2)
C = ((1,0),3)
D = ((2,0),4)


def test_disjoint_groups():
    p = [.1,.2,.3,.2,.2]
    choices = [(A,B,C),(A,B),(C,D),(),()]
    groups,eligible = organize(p,choices,set())
    assert groups=={A:[0,1],C:[2],None:[3,4]}
    assert eligible=={A:(A,B),C:(C,D),None:()}
    groups,eligible = organize(p,choices,{A,B})
    assert groups=={C:[0,2],None:[1,3,4]}
    assert eligible=={C:(C,),None:()}


def test_spent_events_even_if_private_wins():
    p = np.array([.01,.01,.98])
    histories = []
    def low(*event):
        histories.append(event)
        return .01
    used = set()
    rng = np.random.default_rng(77)
    for _ in range(3):
        choice,used_here = compete_visible(p,[(A,),(B,),()],low,used,rng)
        assert not used_here and choice==2
    assert used=={A,B} and histories==[A,B]


def test_rank_coupling_law():
    rng = np.random.default_rng(774411)
    q = np.array([.08,.12,.43,.37])
    events = [(A,B),(A,B),(D,),()]
    n = 18000
    hits = np.zeros(4,dtype=int)
    wins = []
    for _ in range(n):
        values = {e:rng.random() for e in (A,B,D)}
        j,stamp = compete_visible(q,events,lambda a,t:values[a,t],set(),rng)
        hits[j] += 1
        if stamp==(A,B):
            wins.append(_clock([values[A],values[B]]))
    assert np.abs(hits/n-q).max()<.018
    # Conditional on selecting the first .2 of probability, E[-log U]=.2.
    assert abs(np.mean(wins)-.2)<.016
    assert _clock([.5])==math.log(2)


@pytest.mark.skipif("WM_QWEN_TOKENIZER" not in os.environ, reason="external tokenizer not configured")
def test_projector_equivalent():
    from tokenizers import Tokenizer
    from wassermark.prose_generate import ProseWriter
    tok = Tokenizer.from_file(os.environ["WM_QWEN_TOKENIZER"])
    writer = ProseWriter(tok,bytes(32))
    project = EventProjector(writer)
    rng = np.random.default_rng(222003)
    def enc(s):
        return tok.encode(s,add_special_tokens=False).ids
    common = enc(" Новый год. одни и те же слоВа! New steps, a b cd ☕️. на кухне")
    for s in ("","Ёлка","человек как я","abcde FG che","Ёжик,   ","а слов", "оно\nк нам",
              "новая база c латиницей", "e.g. 123", "test,Ёж", "a typical word", " '"):
        base = enc(s)
        ids = common + rng.integers(0,151700,size=100).tolist()+[151645,MASK]
        assert project(base,ids)==project.slow(base,ids)
    broken = enc("🏃")[:1]
    assert project(broken,common)==project.slow(broken,common)
    for bits,value in ((0,None),(8,217),(16,36871)):
        writer = ProseWriter(tok,bytes(32),bits=bits,value=value)
        for mode in MODES:
            sam = VisibleSampler(writer,rng,mode=mode)
            p = rng.random(len(common))
            p /= p.sum()
            previous = set()
            for prefix in ([],[],[MASK],[MASK,*enc("word")],enc("the ")):
                assert sam.draw(p,common,prefix) in common
                assert not previous.intersection(sam.last)
                previous.update(sam.last)
