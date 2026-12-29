"""Small independent checks for S31-F4 and its claimed one-example law."""
from fractions import Fraction
from itertools import combinations, permutations, product
import pytest

from research.geo_fuzzy import balanced as proof
from wassermark import cities as c, balanced_cities as b, geo_fuzzy


def test_parameters_are_first_admissible():
    for mode in (1,2):
        assert next(proof.schedules(mode))==b.PARAMS[mode]
    with pytest.raises(ValueError):
        b._schedule(230,70,4,5,1,1)


def test_all_occupied_pairs_and_direct_decoding():
    for j,(_,_,m,_) in enumerate(c.TABLES):
        for slot in range(m):
            points=b.positions(j,slot)
            for x,y in combinations(points,2):
                assert b.inverse_pair(j,x,y)==slot


def test_unused_pairs_and_role_boundaries():
    # Exhaust both orientations of all unused/used pairs in the small tables.
    for j in (0,1):
        n,s,m,_=c.TABLES[j]
        start=c.OFFSETS[j]
        pairs={xy:k for k in range(m) for xy in combinations(b.positions(j,k),2)}
        assert len(pairs)==m*6
        for x,y in combinations(range(start,start+n+s),2):
            assert b.inverse_pair(j,x,y)==b.inverse_pair(j,y,x)==pairs.get((x,y))
        assert b.inverse_pair(j,start-1,start) is None
        assert b.inverse_pair(j,start,start+n+s) is None


def test_key_api_and_no_legacy_list_on_new_arrangement():
    reader=b.BalancedReader(c.CityKey.demo(634001))
    with pytest.raises(TypeError):
        geo_fuzzy.FuzzyReader(reader)
    for args in ((16,None),(8,-1),(8,256),(8,False),(0,0),(None,0)):
        with pytest.raises(ValueError):
            reader.encode(*args)
    with pytest.raises(ValueError):
        reader.read((),alpha=1.)
    with pytest.raises(ValueError):
        reader.read((c.COUNT,))
    assert not reader.detect("No place names").detected


@pytest.mark.parametrize("bits,value",[(0,None),(8,0),(8,255),(16,1000),(16,65535)])
def test_cross_group_edits(bits,value):
    r=b.BalancedReader(c.CityKey.demo(634003))
    points=r.encode(bits,value)
    for start in c.OFFSETS:
        for i in range(4):
            keep=points[:i]+points[i+1:]
            for seq in (keep,keep+(start,),points+(start,)):
                z=r.read(seq)
                assert z.detected and (z.bits,z.value)==(bits,value)
    for lang in c.LANGS:
        text=r.write(bits,value,lang=lang)
        assert r.detect(text)==r.read(points)


def test_affine_probability_with_all_remaining_permutations():
    # Five competitors with intersection types none, N1, N2, S1 and S2.
    # Each tuple is a legal 2+2 block, 0..5 are north, 6..11 are south.
    true=(0,1,6,7)
    rivals=((2,3,8,9),(0,2,10,11),(1,4,8,10),(3,4,6,11),(4,5,7,9))
    assert all(len(set(a)&set(z))<=1 for a,z in combinations((true,*rivals),2))
    n=s=6
    m=1+len(rivals)
    excess=tuple(sum(i in q for q in rivals) for i in true)
    trials=[]
    for north in permutations((2,3,4,5)):
        for south in permutations((8,9,10,11)):
            image=(0,1,*north,6,7,*south)
            trials.append([frozenset(image[x] for x in q) for q in rivals])
    for a,z in proof.SHAPES:
        for mask in product((0,1),repeat=4):
            cf=proof.coefficients(n,s,m,a,z,mask)
            if cf is None:
                continue
            seen={p for p,v in zip(true,mask,strict=True) if v}
            seen.update(range(2,2+a-sum(mask[:2])))
            seen.update(range(8,8+z-sum(mask[2:])))
            k=max(3,a+z-1)
            bad=sum(any(len(v&seen)>=k for v in sample) for sample in trials)
            assert proof.evaluate(cf,excess)==Fraction(bad,len(trials))
