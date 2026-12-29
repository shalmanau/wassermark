"""The public merge reads no key, does not fill hidden fields and never retries."""
from itertools import combinations_with_replacement,product

from research.paper10 import pair
from wassermark import event_extra


def reference(rows):
    # Independent exhaustive pair comparison and explicit component traversal.
    rest=set(range(len(rows)))
    parts=[]
    while rest:
        seen={min(rest)}
        old=set()
        while old!=seen:
            old=seen.copy()
            for a in old:
                for b in rest-old:
                    if sum(x is not None and x==y for x,y in zip(rows[a],rows[b]))>=2:
                        seen.add(b)
        rest-=seen
        parts.append(tuple(rows[i] for i in sorted(seen)))
    return tuple(parts)


def test_component_logic_all_multisets_of_four_on_two_symbols():
    rows=list(product((None,0,1),repeat=3))
    rows.remove((None,)*3)
    for sample in combinations_with_replacement(rows,4):
        groups=reference(sample)
        assert groups==pair.components(sample)
        reduced,reason=pair.reduce_rows(sample,"pair")
        # A visible representative must dominate every row in the same component.
        full=[]
        enough=0
        for g in groups:
            possible=[a for a in g if all(all(x is None or x==y for x,y in zip(b,a)) for b in g)]
            if not possible:
                assert reason=="conflict" and reduced is None
                break
            full.append(possible[0])
            enough+=int(None not in possible[0] and len(g)>1)
        else:
            assert reduced==(tuple(full) if enough>=2 else sample)
            assert all(v in sample for v in reduced)


def test_explicit_mismatch_causes_no_keyed_call():
    rows=((0,1,1),(1,3,4))
    changed=((0,1,2),rows[1])
    text=event_extra.render(rows,"ru")+" "+event_extra.render(changed,"en")

    class RejectCall:
        def detect(self,*args,**kwargs):
            raise AssertionError("A conflict must abstain without inspecting the key")
    request,result=pair.detect(RejectCall(),text)
    assert request.reason=="conflict"
    assert result is None


def test_partial_coverage_and_no_key_retry():
    rows=((0,1,1),(1,3,4),(2,5,6))
    alt=((0,None,1),(1,3,None),rows[2])
    text=event_extra.render(rows,"ru")+" "+event_extra.render(alt,"en")
    got=[]

    class Count:
        def detect(self,text,*,alpha):
            got.append((text,alpha))
            return False
    request,result=pair.detect(Count(),text)
    assert result is False
    assert request.reason=="pair"
    assert got==[(request.text,.001)]
    assert event_extra.extract(request.text)==rows


def test_single_role_cannot_be_filled_from_a_guess():
    rows=((0,1,1),(1,3,4))
    lone=(0,None,None)
    assert pair.reduce_rows(rows+rows+(lone,),"pair")==((*rows,lone),"pair")
    assert pair.reduce_rows(rows[:1]+rows,"pair")==((rows[0],*rows),"unchanged")
    assert pair.reduce_rows(rows+rows,"raw")==((*rows,*rows),"unchanged")
    assert pair.reduce_rows(rows+rows,"exact")== (rows,"exact")


def test_full_page_trial_inventory_and_paired_recount():
    from collections import Counter,defaultdict
    from fractions import Fraction
    import json
    from math import comb
    from pathlib import Path
    root=Path(__file__).parents[1]/"research"/"paper10"
    raw=json.loads((root/"whole.json").read_bytes())
    scored=json.loads((root/"whole_scores.json").read_bytes())
    assert len(raw)==168
    assert len(scored["rows"])==252
    options={"positive":(1,2),"negative":(1,2),"partial":(2,),
             "negative_partial":(2,),"conflict":(2,)}
    assert {(r["i"],r["case"],r["page"],r["dpi"]) for r in raw}=={
        (i,case,p,d) for i in range(12) for case,pages in options.items()
        for p in pages for d in (150,300)}
    counts=defaultdict(set)
    totals=defaultdict(lambda:{mode:Counter() for mode in pair.MODES})
    for row in scored["rows"]:
        tag=row["condition"]
        counts[tag].add(row["i"])
        for mode in pair.MODES:
            result=row[mode]
            totals[tag][mode][result["status"]]+=1
            if result.get("transform")=="conflict":
                assert result["p"]==1. and not result["detected"]
            if result.get("detected"):
                assert result["p"]<=.001
    assert totals==scored["summary"]
    assert all(v==set(range(12)) for v in counts.values())
    for dpi in ("150","300"):
        rows=[r for r in scored["rows"] if r["condition"]=="partial_2_"+dpi]
        wins=sum(r["pair"]["status"]=="correct" and r["exact"]["status"]!="correct" for r in rows)
        losses=sum(r["pair"]["status"]!="correct" and r["exact"]["status"]=="correct" for r in rows)
        n=wins+losses
        tail=Fraction(sum(comb(n,k) for k in range(min(wins,losses)+1)),2**n)
        assert abs(float(min(1,tail*4))-scored["paired"][dpi]["adjusted_p"])<1.e-12
