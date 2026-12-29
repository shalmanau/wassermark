"""Public span matching should never ask the reader to choose between scores."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json

from research.paper10 import align,pair

EN="After the storm, a distracted farmer carried a lightweight box past the playground."
RU="После бури рассеянный фермер нёс лёгкую коробку мимо площадки."
FOIL="После дождя грустный повар нашёл красный шарф возле школы."


def test_roles_localize_a_pair_regardless_of_script_order():
    for order in ((EN,RU),(RU,EN)):
        for place in range(3):
            lines=list(order)
            lines.insert(place,FOIL)
            req=align.prepare(" ".join(lines))
            assert req.reason=="align"
            assert ("фермер" in req.text)==(order[0]==RU)
            assert ("farmer" in req.text)==(order[0]==EN)
    altered=RU.replace("лёгкую ","")
    assert "farmer" in align.prepare(altered+" "+EN).text
    assert align.prepare(FOIL)==pair.prepare(FOIL)


def test_one_keyed_query_or_none_even_on_conflict():
    seen=[]
    class Reader:
        def detect(self,text,*,alpha):
            seen.append(text)
            return "no"
    req,result=align.detect(Reader(),RU+" "+EN.replace("farmer","baker"))
    assert req.reason=="span_conflict" and not seen and result is None
    req,result=align.detect(Reader(),FOIL+" "+RU+" "+EN)
    assert req.reason=="align" and seen==[req.text] and result=="no"


def test_first_occurrence_pruning_does_not_change_the_best_pair():
    fields=(0,1,2,3,4,5,6)
    for start in range(3):
        a,b,c=(align.Span(start+10*i,start+10*i+7,fields,"ru") for i in range(3))
        d,e=(align.Span(8+10*i,12+10*i,fields,"en") for i in range(2))
        spans=tuple(sorted((a,b,c,d,e),key=lambda s:(s.start,s.end)))
        direct=max(align.candidate(x,y) for x,y in product((a,b,c),(d,e)))
        assert align.candidate(*[align.best_by_language(spans,lang)[0] for lang in ("ru","en")])==direct


def test_aligned_inventory_has_no_unaccounted_trials_or_lost_orders():
    base=Path(__file__).parents[1]/"research"/"paper10"
    raw=json.loads((base/"align.json").read_bytes())
    all_scores=json.loads((base/"align_scores.json").read_bytes())
    assert len(raw)==120
    assert len({(i["i"],i["case"],i["dpi"]) for i in raw})==120
    assert all(len(all_scores[g]["rows"])==180 for g in ("grammar","orders"))
    for d in ("150","300"):
        comparison=all_scores["grammar"]["paired"][d]
        assert comparison["only_align"]==12 and comparison["only_single"]==0
        assert comparison["adjusted_p"]==float(Fraction(4,2**12))
    assert all(row["align"]==row["pair"] for row in all_scores["orders"]["rows"])
