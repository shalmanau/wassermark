"""Small independent exhaustive checks. No parser weights needed."""
from itertools import combinations, product
from random import Random
from types import SimpleNamespace

from research.phrase_s65.patches import Version
from research.prose_model.trees import Node

from .cube import masks, prefix_free, Choice, choose, disjoint, sentence
from .frames import templates
from .operators import Edit, free_max
from .run import stress_witness


def test_masks_exhaust_all_descendants():
    for mask in range(1024):
        assert list(masks(mask))==[a for a in range(mask,-1,-1) if a & mask == a]


def test_prefix():
    assert not prefix_free([("в",),("о",),("в","лесу")])
    assert not prefix_free([("о",),("а",),("о",)])
    assert not prefix_free([()])
    assert prefix_free([("я","дома"),("я","уехал"),("ты",)])


def test_free_upper():
    rng = Random(31)
    for _ in range(40):
        ops = []
        for i in range(10):
            a,b = sorted(rng.sample(range(11),2))
            ops.append(Edit(a,b,str(i),"test",i,True))
        size = max(len(choice) for k in range(11)
                   for choice in combinations(ops,k) if disjoint(choice))
        assert len(free_max(ops))==size
        assert disjoint(free_max(ops))


def test_budget_dp_matches_exhaustion():
    rng = Random(63)
    for _ in range(40):
        options = [[Choice(0,0,0,(),[])]+[Choice(rng.randrange(9),rng.randrange(8),j,
                                                 (None,)*(j+1),[]) for j in range(3)]
                   for _ in range(5)]
        def cmp(seq):
            return (-sum(v.slots for v in seq),sum(v.penalty for v in seq),sum(v.cost for v in seq))
        best = min(cmp(row) for row in product(*options) if cmp(row)[2]<=12)
        assert cmp(choose(options,12))==best


def test_stress_dp():
    groups = [
        [{"cost":0,"price":0},{"cost":2,"price":4},{"cost":4,"price":7}],
        [{"cost":0,"price":0},{"cost":2,"price":2},{"cost":1,"price":1}],
    ]
    assert stress_witness(groups,4,6)==(4,(1,1))
    assert stress_witness(groups,5,8)==(5,(2,2))


def test_repeated_application_needs_all_subsets():
    class Fake:
        base = Version("а б в г",("а","б","в","г"),0,())
        options = [Edit(i,i+1,x,"test",i,True) for i,x in enumerate("деёж")]

        def corroborated(self,edits):
            seq = list(self.base.seq)
            for op in edits:
                seq[op.a]=op.form
            assert not ({p.a for p in edits}>{0,2})
            if {p.a for p in edits}=={0,2}:
                return "bad_pair",None
            # Deliberately non-monotone costs. Use the most expensive subset.
            v = Version(" ".join(seq),tuple(seq),5 if len(edits)==2 else 1,())
            return None,SimpleNamespace(version=v)
    best,data,union = sentence(Fake(),"P")
    assert data["independent"]==3
    assert data["passing_subsets"]=={1:4,2:5,3:2}
    assert data["rejected_subsets"]=={"bad_pair":1,"subset":3}
    assert len(union)==12
    assert max(x.cost for x in best if x.slots==3)==5
    assert all(len(x.row)==1<<x.slots for x in best)


def test_lexical_case_and_age():
    tree = (
        Node("Возле","возле","ADP","",2,"case"),
        Node("новой","новый","ADJ","Case=Gen|Number=Sing",2,"amod"),
        Node("школы","школа","NOUN","Case=Gen|Number=Sing",-1,"root"),
    )
    proposals = list(templates(tree))
    assert (0,3,"Рядом с новой школой","case") in proposals
    # A mere possessive before a person must not trigger the locative rule.
    personal = [Node("У","у","ADP","",1,"case"),Node("него","он","PRON","Case=Gen",-1,"root")]
    assert not list(templates(personal))
    age = (Node("в","в","ADP","",2,"case"),Node("десять","десять","NUM","",2,"nummod"),
           Node("лет","год","NOUN","Case=Gen|Number=Plur",-1,"root"))
    assert (0,3,"В возрасте десяти лет","age") in list(templates(age))
