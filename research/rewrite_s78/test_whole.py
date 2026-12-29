from math import log
from research.rewrite_s78.whole import Site, choose, normalize, path_score
from research.rewrite_s78.whole_review import summarize


def test_cross_invariant():
    xx,xy,yx,yy=-2.,-3.,-4.,-1.
    expected=path_score(xx,xy,yx,yy)
    a,b,c,d=10,20,50,100
    assert path_score(xx+a+c,xy+a+d,yx+b+c,yy+b+d)==expected
    assert path_score(xx,xy,xx,xy)==0


def test_gating_and_ties():
    x=dict(word="дом",L=-3,F=-6,J=-8,xx=-1,xy=-6,yx=-4,yy=-1)
    y=dict(word="дуб",L=-2,F=-7,J=-8,xx=-1,xy=-7,yx=-3,yy=-1)
    assert choose([y,x])==dict(L=0,F=1,J=1,JT=None)
    assert all(v is None for v in choose([]).values())
    z=dict(word="мир",L=-1,F=-2,J=-1,xx=-1,xy=-2,yx=-1,yy=-1)
    assert choose([x,y,z])["JT"]==2
    assert normalize("Ёлка")=="елка"


def test_reassembly_and_rejections():
    task=Site("fixture",0,3,7,"Он взял книгу.")
    assert task.render("купил")=="Он купил книгу."
    arms={"P":None,"G":None,"L":None,"F":None,"J":0,"JT":0}
    refs=[dict(doc="gazeta-0",pair=arms)]
    result=summarize(refs,{0:dict(grade="011")})
    assert result["quality"]["J"]["public_wrong"]==1
    assert result["quality"]["F"]["public_wrong"]==0
    assert not result["passed"]
