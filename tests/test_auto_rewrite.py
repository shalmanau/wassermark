from functools import reduce
from itertools import product
from operator import xor

import numpy as np
import pytest

from research.auto_rewrite.channel import Reader
from research.auto_rewrite.drafts import spans
from research.auto_rewrite.judge import BIT
from research.auto_rewrite.search import Choice,Grid,Half,solve,partition
from research.auto_rewrite.moments import moments
from research.auto_rewrite.verify import cartesian,holes,supports
from wassermark.sentence_bytes import SentenceBytes,_low_rank

KEY = np.random.default_rng(42).bytes(44)
TEXT = "These words form a complete sentence. "*10


def test_finite_reference():
    assert len(cartesian())==192
    assert len(holes())==2
    assert supports()[6]["count"]==21
    for d in (10,15,20):
        exact = moments((32,32,32,32),d)
        assert exact["lower"]==exact["upper"]==1


@pytest.mark.parametrize("alpha",[.01,.001])
def test_rank(alpha):
    r = Reader(KEY,alpha)
    for n in range(1,33):
        if r.active(n):
            matrix = r.tables(n)
            rank = _low_rank(y[1<<b] for b in range(5) for y in matrix)
            assert rank==max(r.active(n).values())
        assert 0<=r.fee(n)<=alpha
    assert not r.decode("").detected
    assert not r.decode("No.").detected
    assert not r.decode(TEXT*4).detected


def test_null_exact():
    r = Reader(KEY,.001)
    assert r.active(4)=={0:19}
    assert sum(r.correct(o,4).detected for o in range(1<<19))==125
    assert r.fee(4)==125/(1<<19)


@pytest.mark.parametrize("bits",BIT)
@pytest.mark.parametrize("word_xor",[True,False])
def test_roundtrip(bits,word_xor):
    r = Reader(KEY,word_xor=word_xor)
    n = 10
    seq = r.symbols(TEXT)
    target0 = reduce(xor,(row[z] for row,z in zip(r.tables(n),seq,strict=True)))
    for v in ([0,(1<<bits)-1] if bits else [None]):
        target,d = r.center(n,v,bits)
        offset = (r.offset ^ target ^ target0) & ((1<<d)-1)
        p = Reader(KEY[:32]+offset.to_bytes(12,"little"),word_xor=word_xor)
        assert p.decode(TEXT).value==v and p.decode(TEXT).bits==bits
        for i in range(n):
            for z in range(32):
                hit = p.read(seq[:i]+(z,)+seq[i+1:])
                assert hit.detected and hit.bits==bits and hit.value==v
        assert p.decode(TEXT.replace("These words","Different words",1)).detected
    with pytest.raises(ValueError):
        r.center(5,0,0)
    with pytest.raises(ValueError):
        r.center(10,16,4)


def test_half_solver():
    rng = np.random.default_rng(29)
    for _ in range(80):
        groups = [[(int(rng.integers(32)),Choice("",0,0 if not j else int(rng.integers(50))))
                   for j in range(int(rng.integers(1,5)))] for _i in range(5)]
        sides,counts = partition(groups,limit=10)
        groups = [g[:c] for g,c in zip(groups,counts)]
        a,b = [Half(i,groups) for i in sides]
        assert max(len(a.s),len(b.s))<=10
        for target in range(8):
            got = solve(a,b,target,3)
            optimum = min((sum(c.cost for _,c in x) for x in product(*groups)
                           if reduce(xor,(h for h,_ in x))&7==target),default=None)
            assert (None if got is None else got[2])==optimum


@pytest.mark.parametrize("r",[Reader(KEY),SentenceBytes(KEY),SentenceBytes(KEY,symbol_bits=5)])
def test_grid(r):
    row = dict(text=TEXT,slots=spans(TEXT))
    opts = [[Choice(s["body"],0,0)]+[Choice(s["body"]+" "+c,1,j+1)
             for j,c in enumerate("abcdef")] for s in row["slots"]]
    grid = Grid(r,row,opts,limit=1000)
    for b in (0,8,16):
        value = 0 if b else None
        grid.write(value,b)
    # Force the exact zero-message center by changing only the offset.
    t,d = grid.center(0,8)
    obs = reduce(xor,(g[0][0] for g in grid.groups))
    offset = int.from_bytes(KEY[32:],"little")^t^obs
    key = KEY[:32]+offset.to_bytes(12,"little")
    other = Reader(key) if isinstance(r,Reader) else SentenceBytes(key,symbol_bits=r.s)
    written = Grid(other,row,opts,limit=1000).write(0,8)
    assert written.text==TEXT and written.cost==0


def test_masked_morphology_and_pair_spacing():
    from research.auto_rewrite.masked import compatible,locations,variants,Patch
    source = "The strong wind made local visitors suddenly depart"
    idx = {w:(i,a,b) for i,a,b,w in locations(source)}
    assert "made" not in idx and "The" not in idx
    assert compatible("workers","visitors") and not compatible("workers","visitor")
    changes = [Patch(*idx[w],v,1.0,False) for w,v in
               [("strong","heavy"),("wind","breeze"),("visitors","tourists")]]
    out = variants(source,changes)
    assert len(out)==5 and sum(len(x["edits"])==2 for x in out)==2
    assert all("heavy breeze" not in o["body"] for o in out)


def test_teacher_order_swap_and_filter():
    from research.auto_rewrite.teacher import merge_scores
    jobs = [dict(id=0,control=True),dict(id=1,control=False),dict(id=2)]
    rows = []
    for i,arr in enumerate(((3,4),(1,-4),(5,5))):
        for flip,margin in enumerate(arr):
            z = margin*(-1 if flip else 1)
            rows.append(dict(id=i,reversed=bool(flip),A=z,B=0.,margin=margin,top=32,
                             p_A=.7 if i!=2 else .01,p_B=.2))
    report = merge_scores(list(reversed(rows)),jobs,letters=(32,33))
    assert [r["keep"] for r in report]==[True,False,False]
    assert report[0]["correct"] and report[1]["correct"]
    with pytest.raises(ValueError):
        merge_scores(rows+rows[:1],jobs,letters=(32,33))
    rows[0]["A"] -= 1
    with pytest.raises(ValueError):
        merge_scores(rows,jobs,letters=(32,33))


def test_teacher_singletons_control_per_document():
    from research.auto_rewrite.teacher import authorize
    from research.auto_rewrite.teacher_pack import entries
    from research.auto_rewrite.masked import Patch,variants
    text = "A large gathering requires extra space."
    slots = spans(text)
    slots[0]["choices"] = variants(slots[0]["body"],[
        Patch(1,2,7,"big",0,True),Patch(4,27,32,"additional",0,True)])
    for j,c in enumerate(slots[0]["choices"]):
        c["sample"] = j
        c["keep"] = True
    docs = [dict(id=0,text=text,slots=slots)]
    jobs = entries(docs)
    assert len(jobs)==2
    slots[0]["eligible"] = slots[0].pop("choices")
    decisions = [dict(keep=True,mean=3.0),dict(keep=False,mean=0.0)]
    filtered,counts = authorize(docs,jobs,decisions)
    assert counts==dict(one=1,two=0)
    assert filtered[0]["slots"][0]["eligible"][0]["keep"]
    assert slots[0]["eligible"][-1]["keep"]


def test_fixed_private_rank_and_duplicates():
    from research.auto_rewrite.fixed import peel,price
    r = Reader(KEY,.001)
    assert price(r,4,0)==(False,r.fee(4),1.,1.)
    assert price(r,4,15)==(True,r.fee(4),r.fee(4),r.fee(4))
    a,b = tuple(range(4)),tuple(range(4,8))
    records = peel(r,[a,b,a,()],8)
    assert [None if t is None else t["phase"] for t in records]==[
        "residual","peeled","residual",None]
    assert records[0]["bound"]==1 and not records[0]["full"]
    assert records[1]["bound"]==r.fee(4) and records[2]["bound"]==r.fee(4)


def test_sequential_tail():
    from research.auto_rewrite.fixed import poisson_sf
    p = [0,.1,.25,.5,1.]
    for k in range(len(p)+2):
        exact = sum(np.prod([q if x else 1-q for q,x in zip(p,z,strict=True)])
                    for z in product((False,True),repeat=len(p)) if sum(z)>=k)
        assert poisson_sf(p,k)==pytest.approx(exact)


def test_shared_law_overlapping_windows():
    from research.auto_rewrite.shared import distribution
    f = np.zeros((3,4,1024),dtype=np.uint16)
    x = np.arange(1024)
    for j,k in enumerate((8,4,0,0)):
        f[0,j,:] = (x>>k)&1
    f[2] = 3
    # Bit 8 feeds the first three windows, bit 16 feeds the last independently.
    expected = np.zeros(13,dtype=np.int64)
    expected[[0,1,3,4]] = 1<<24
    expected[[0,12]] += 1<<26
    np.testing.assert_array_equal(distribution(f),expected)


def test_shared_one_document_per_shift():
    from research.auto_rewrite.shared import details,observations,SIZE
    r = Reader(KEY,.01)
    docs = observations(r,[tuple(range(4))]*4)
    result = details(r,docs)
    mass = int(SIZE*r.fee(4))
    assert result["histogram"]==[SIZE-mass,0,0,0,mass]
    assert result["variance"]==pytest.approx(4*result["independent"])


def test_external_holm_and_grouping():
    from research.auto_rewrite.external_eval import paired
    methods = ["S24","S12-A5","S24-W"]
    report = [dict(method=m,b=8,alpha=.001,model="all",per_source=[int(m!="S12-A5")]*12)
              for m in methods]
    first,second = paired(report)
    assert first["p"]==2/4096 and first["holm"]==4/4096
    assert second["p"]==second["holm"]==1


def test_matching_collisions_are_not_unique_counts():
    from research.auto_rewrite.translation import matching,volume,capacity
    # Each translator has three distinct outputs, but no common triple survives.
    edges = [("a","x"),("a","y"),("a","z"),("b","x"),("c","x"),("b","x")]
    picks = matching(edges)
    assert len(picks)==2
    assert all(len({edges[j][s] for j in picks})==2 for s in (0,1))
    assert volume([2,3,4],0)==1
    assert volume([2,3,4])==7
    assert volume([2,3,4],2)==18
    assert volume([2,3,4],3)==24
    assert capacity([1,1,1])["success"][8]==pytest.approx(.001/256)


def test_matching_symbol_roundtrip():
    from research.auto_rewrite.t_eval import Variant,setup,reconstruct,trial
    r = Reader(KEY)
    groups = []
    for i,word in enumerate(("one","two","three","four","five","six","seven","eight")):
        values = [word,word+" hundred"]
        groups.append([Variant(2*i+j,v,True,10*j,v+".",v+".",v+".") for j,v in enumerate(values)])
    prepared = setup(r,groups,"en")
    # Pick a deterministic test offset so the second variant in slot zero works.
    source = [group[i==0] for i,group in enumerate(groups)]
    text = " ".join(v.en for v in source)
    z = r.symbols(text)
    r.offset = reduce(xor,(row[v] for row,v in zip(r.tables(len(z)),z,strict=True)))
    chosen = reconstruct(r,prepared,None,0)
    assert r.decode(" ".join(v.en for v in chosen)).detected
    doc = dict(id=0,index=0,text=text,slots=spans(text))
    hit = next(trial(doc,r,prepared,"en",2027,True))
    assert hit["success"] and hit["substitutions"]==31*8
