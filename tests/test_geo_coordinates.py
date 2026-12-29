from collections import Counter
from itertools import combinations
from math import comb
import pytest
from wassermark import cities as c
from wassermark import geo_coordinates as g


def test_volume_with_duplicate_cells():
    # Exhaustive verification with different cell sizes on both sides.
    for coords in ("aabbbbccc", "abccc", "aa", "ab"):
        for nobs in [0,1,2,3,4]:
            for obs in combinations("aabbcc",nobs):
                t=Counter(obs)
                groups=[(coords.count(k),r) for k,r in t.items()]
                dist=Counter(sum((Counter(pair)&t).values()) for pair in combinations(coords,2))
                assert g.pair_counts(len(coords),groups)==tuple(dist[k] for k in range(3))


def test_distinct_reproduces_three_hit_volume():
    for j,(n,s,m,_) in enumerate(c.TABLES):
        a,b,d,e=(1,1),(2,2),(-1,1),(-2,2)
        volume=g.volumes(j,Counter([a,b,d,e]),{x:(1,) for x in (a,b,d,e)})
        assert volume==(1,1+2*(n-2)+2*(s-2))
        assert volume[1]*m/(comb(n,2)*comb(s,2))<=.001


def test_parser_and_rounding():
    assert g.rounded(-35,10)==-40 and g.rounded(35,10)==40
    expected=((5*g.UNIT,-20*g.UNIT),(-11*g.UNIT//2,30*g.UNIT))
    for text in ("5° N, 20° W. 5.5 S 30 E",
                 "5° с. ш., 20° з. д., 5,5° ю. ш., 30° в. д.",
                 "5 градусов северной широты, 20 градусов западной долготы. 5,5 Ю 30 В",
                 "5 degrees north, 20 degrees west. 5.5°S 30°E"):
        assert g.extract(text)==expected
    assert not g.extract("200 N 3 E, 9 S 280 W, 0°")
    assert len(set(g.grid("A")[0]))==c.COUNT
    with pytest.raises(ValueError):
        g.grid("unknown")


@pytest.mark.parametrize('profile',["I","A","fine","coarse"])
def test_profile(profile):
    author=c.CityReader(c.CityKey.demo(634103))
    reader=g.CoordinateReader(author,profile)
    for width,num in [(0,None),(8,251),(16,245)]:
        ids=author.encode(width,num)
        text=g.render(ids,profile)
        coords=g.extract(text)
        assert tuple(reader.points[i] for i in ids)==coords
        assert reader.detect(text)==reader.read(coords[::-1])
        result=reader.read(coords)
        assert not result.detected or (result.bits,result.value)==(width,num)
        if profile=="A":
            assert result.detected
        assert not reader.detect(c.render(ids)).detected
        assert not reader.read(coords*2).detected
        assert not reader.read(coords,alpha=1e-14).detected
        with pytest.raises(ValueError):
            reader.read(coords,alpha=0)


def test_prespecified_map_tasks():
    from research.geo_coordinates.blind import assignments
    from research.geo_coordinates.score import retype
    from research.geo_coordinates.tasks import rows,design
    labels=design()
    schedule=assignments()
    assert len(labels)==72
    assert {k for block in schedule for k in block}=={j for j,(_,t) in enumerate(labels) if t["i"]%16<4}
    for block in schedule:
        assert len({k%36 for k in block})==8
    for (profile,t),row in zip(labels,rows(),strict=True):
        points=g.extract(row["input"])
        assert points==tuple(g.grid(profile)[0][i] for i in t["ids"])
        if profile=="I":
            assert g.extract(retype(row["input"]))==points


def test_adaptive_corrects_any_single_cell_on_all_shapes():
    # The unlabelled overlap pattern of a one-point change is determined by
    # position, repeated/new/outsider, and hemisphere. Include both other widths.
    for seed in (661,673):
        author=c.CityReader(c.CityKey.demo(seed))
        r=g.CoordinateReader(author,"A")
        for b,v in ((0,None),(8,251),(16,64000)):
            ids=author.encode(b,v)
            cells=[r.points[x] for x in ids]
            probes={*cells,(1,0)}
            for j,(n,s,*_) in enumerate(c.TABLES):
                for start,count in ((c.OFFSETS[j],n),(c.OFFSETS[j]+n,s)):
                    probes.add(r.points[next(k for k in range(start,start+count) if k not in ids)])
            for j in range(4):
                reduced=cells[:j]+cells[j+1:]
                for altered in [reduced]+[reduced+[z] for z in probes]:
                    h=r.read(altered)
                    assert (h.detected,h.bits,h.value)==(True,b,v)
