"""Small deterministic tests without model weights or network calls."""
import csv
from math import isclose, log, prod

from research.phrase_s65.engine import Q,R
from .catalog import HERE,load
from .measure import choose, freeze, summary
from .probe import Probe, measures
from .review import packets


def test_precommitted_sample_and_sources():
    table = load("catalog.json")
    assert len(table)==102 and sum(len(r["choices"]) for r in table)==197
    seen = set()
    for judge,pack,links in packets(table):
        assert len(pack)==2 and len(links)==14
        assert len({i for i,_ in links})==14
        for i,k in links:
            assert table[i]["review"] and i not in seen
            assert sorted(k)==list(range(len(table[i]["choices"])))
            seen.add(i)
    assert seen == {i for i,r in enumerate(table) if r["review"]}


def test_left_to_right_masks():
    class Tokenizer:
        mask_token_id = 0
        cls_token_id = 3
        sep_token_id = 4

    m = Probe.__new__(Probe)
    m.tokenizer = Tokenizer()
    m.pieces = lambda w:tuple(w)
    words = [(8,),(7,6,9),(5,)]
    assert list(m.inputs(words,1,True))==[((3,8,0,5,4),2,None)]
    Tokenizer.unk_token_id = -1
    assert list(m.inputs(words,1))==[
        ((3,8,0,0,0,5,4),2,7),
        ((3,8,7,0,0,5,4),3,6),
        ((3,8,7,6,0,5,4),4,9)]


def test_bidirectional_cancellation_for_exact_conditionals():
    p,q = (.15,.45,.4),(.7,.1,.2)
    for prior in (.01,.37,.98):
        ratio = [log(x*prior/(y*(1-prior))) for x,y in zip(p,q)]
        forward = sum(x*r for x,r in zip(p,ratio))
        backward = -sum(y*r for y,r in zip(q,ratio))
        truth = sum((x-y)*log(x/y) for x,y in zip(p,q))
        assert isclose(forward+backward,truth,abs_tol=1.e-12)


def test_ties_and_missing_context():
    item = dict(measures(4,.52,.5,None),forward=[1],backward=[])
    assert item["D"]==.5
    assert choose([item,item],"gate")==0
    assert choose([item,item],"both") is None
    assert choose([dict(item,E=.501)],"gate") is None
    assert choose([dict(item,B=.241)],"gate") is None
    assert choose([dict(item,A=.51)],"gate") is None
    assert choose([dict(item,D=.61)],"gate") is None


def test_csv_reconstructs_upper_bounds_without_model_scores():
    table = load("catalog.json")
    scores = load("scores.json")
    assert freeze(table,scores)==load("decisions.json")
    result = summary(table,scores,load("grades.json"))
    assert result==load("summary.json")
    rows = list(csv.DictReader((HERE/"review.csv").open()))
    assert sum(bool(row["grade"]) for row in rows)==82
    assert sum(row["grade"]=="111" for row in rows)==14
    for doc in result["documents"]:
        sites = {}
        for r in rows:
            if int(r["doc"])==doc["doc"]:
                sites.setdefault((r["sentence"],r["token"]),[]).append(r)
        assert len(sites)==doc["lexical"]
        n = {i:sum(r["grade"] in ("","111") for r in choices) for i,choices in sites.items()}
        assert doc["binary_upper"]==2**(doc["fixed"]+sum(v>0 for v in n.values()))
        assert doc["mixed_upper"]==2**doc["fixed"]*prod(1+v for v in n.values())
    assert sum(d["oracle_upper"] for d in result["documents"])==100
    assert sum(d["meaning_oracle"] for d in result["documents"])==22
    assert Q["one"]==R//67600
