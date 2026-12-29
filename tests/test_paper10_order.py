"""Public order must be a property of the text, never of the score."""
import json
from itertools import product
from pathlib import Path

from research.paper10 import align,ordered,role_bound,role_enum
from wassermark import grammar_structure as gs,grammar_verb as gv

BASE=Path(__file__).parents[1]/"research"/"paper10"


def test_public_orders_cover_every_concept_and_form_at_least_once():
    for lang,style,j,v in product(("en","ru"),range(3),range(gv.CAPACITY[0]),range(gv.CAPACITY[-1])):
        x=(j,)*6+(v,)
        text=gs.normalize(gs.render(x,lang,style))
        words=gv.ge._WORD.findall(text)
        fields=[cell for w in words if (cell:=align.term(w)) is not None]
        assert len(words)<=17
        assert "".join(str(role) for _,role,_ in fields)==ordered.ORDERS[lang][gs.kind(x,style)]
        assert all(cell_lang==lang and x[role]==value for cell_lang,role,value in fields)


def test_p5_finite_certificate_and_real_crossings():
    observed=role_enum.check()
    assert observed==json.loads((BASE/"role_enum.json").read_bytes())
    for kind,row in observed["summary"].items():
        assert row["span_conflict" if kind=="conflict" else "target"]==648
        assert row["any_mixed_window"]==408
    assert role_bound.check()==json.loads((BASE/"role_bound.json").read_bytes())


def test_p5_unseen_words_and_conflicts_do_not_prompt_multiple_queries():
    table=role_enum.labels()
    pattern=tuple(ordered.ORDERS[l][j] for l,j in (("ru",1),("ru",2),("en",0),("en",2)))
    calls=[]
    class Reader:
        def detect(self,text,*,alpha):
            calls.append((text,alpha))
            return False
    for kind in ("normal","partial","conflict"):
        for words,_ in role_bound.choices(table,pattern,kind):
            calls.clear()
            request,result=ordered.detect(Reader()," and ".join(words))
            if kind=="conflict":
                assert not calls and result is None and request.reason=="span_conflict"
            else:
                assert calls==[(request.text,.001)] and result is False
                assert request.reason=="order"


def test_fresh_order_conditions_and_no_selective_omissions():
    records=json.loads((BASE/"order.json").read_bytes())
    scores=json.loads((BASE/"order_scores.json").read_bytes())
    assert len(records)==len({(r["i"],r["case"]) for r in records})==64
    assert len(scores["rows"])==len({(r["i"],r["condition"]) for r in scores["rows"]})==192
    assert all(len([r for r in scores["rows"] if r["condition"]==k])==16 for k in scores["summary"])
    assert all(sum(x.values())==16 for row in scores["summary"].values() for x in row.values())
    assert scores["paired"]["flex"]["adjusted_p"]==.125
    assert scores["paired"]["minilm"]["adjusted_p"]==1.
