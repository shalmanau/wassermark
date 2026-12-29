"""S27. Synthetic answers only. No detector-guided changes to GPU material."""
from dataclasses import replace
from hashlib import sha256

import pytest

from research.creative_events import blind, evaluate as ev, workload as w
from wassermark.event_extra import render


def test_preregistered_input():
    w.check()
    assert len(w.jobs()) == 36
    assert sha256((w.HERE/"gpu_input.jsonl").read_bytes()).hexdigest() == blind.DIGEST
    assert [w.specification(i)[0] for i in range(12)] == [2,3,4]*4
    for i in range(12):
        assert len(set(blind.permutation(i))) == 6
        assert w.input_facts(i,"direct") != w.input_facts(i,"note")


def test_copying_and_pairwise_test():
    assert not ev.copied8("an idea or two in this phrase","an idea or two in this phrase")
    assert ev.copied8("I had this one idea and said why not?",
                      "HAD, this one idea, and said, Why not.")
    assert ev.compare({0:True},{0:True})["bonferroni"] == 1
    assert ev.compare(dict.fromkeys(range(8),True),dict.fromkeys(range(8),False)) == {
        "note_only":8,"direct_only":0,"unadjusted":2/256,"bonferroni":4/256}


def test_marker_is_not_zero_or_negative():
    detector = w.reader(0)
    present = detector.detect(detector.write(None,n=2))
    zero = detector.detect(detector.write(b"\0\0",n=2))
    absent = detector.detect("")
    assert ev.classify(present,None,2,False) == ev.classify(zero,b"\0\0",2,False) == "correct"
    assert ev.classify(present,b"\0\0",2,False) == ev.classify(zero,None,2,False) == "wrong"
    assert ev.classify(zero,b"\0\0",3,False) == "wrong"
    assert ev.classify(replace(zero,bits=8),b"\0\0",2,False) == "wrong"
    assert ev.classify(absent,None,2,False) == "refusal"
    assert ev.classify(present,None,2,True) == "false_positive"
    assert ev.classify(absent,None,2,True) == "negative"


def test_whole_synthetic_export_and_gate():
    answers = [dict(source=i, arm=a, model=m, tokens=125, capped=False, seconds=4,
                    prompt_tokens=130, forwards=78, text=render(w.events(i,a)))
               for i in range(12) for m in w.MODELS for a in w.ARMS]
    labels = {str(i):["11111"]*6 for i in range(12)}
    result = ev.evaluate(answers,labels)
    assert result["passed"]
    assert result["models"]["fast"]["table"]["note"]["joint"] == 12
    assert all(r["all_triples"] and r["exact_table"] for r in result["outputs"])
    for i in (0,3,6):
        labels[str(i)][blind.permutation(i).index(("ar","note"))] = "01111"
    result = ev.evaluate(answers,labels)
    assert not result["passed"]
    assert not result["models"]["ar"]["checks"]["subgroups"]
    assert result["models"]["ar"]["table"]["note"]["joint"] == 9
    assert result["models"]["fast"]["accepted"]
    with pytest.raises(ValueError):
        ev.evaluate(answers[:-1],labels)
