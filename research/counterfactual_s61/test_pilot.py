from itertools import product
from research.counterfactual_s61.pilot import distance,lcs,rankings,reason,sequence


def test_lcs_symmetry():
    def subs(s):
        return {tuple(t for t,keep in zip(s,mask) if keep) for mask in product([0,1],repeat=len(s))}
    strings=[s for n in range(5) for s in product("ab",repeat=n)]
    for s,t in product(strings,repeat=2):
        c=subs(s)&subs(t)
        assert lcs(s,t)==min(c,key=lambda v:(-len(v),v))==lcs(t,s)


def test_filters():
    x="В 1999 году Вера работала в школе."
    assert reason(x,x)=="copy"
    assert reason(x,x.replace("1999","1998"))=="numbers"
    assert reason(x,x.replace("Вера","Галя"))=="names"
    assert reason(x,x.replace("Вера","Вера не"))=="negation"
    assert reason(x,x.replace("В 1999 году","С 1999 года")) is None
    assert distance(sequence("За два дня"),sequence("Через два дня"))==1
    assert distance([],["а"])==1


def test_rankings_and_rejections():
    opts=[dict(candidate=i,cost=d,gain=g,reverse=r,direct_per_token=f) for i,(d,g,r,f) in enumerate(
          [(2,0.,10,0),(1,-1.,4,5),(1,1.,2,3)])]
    assert rankings(opts)==dict(first=0,nearest=1,reverse=0,gain=2,positive=2,direct_near=1,reverse_near=1,gain_near=2)
    assert rankings(opts[:2])["positive"] is None
    assert set(rankings([]).values())=={None}
