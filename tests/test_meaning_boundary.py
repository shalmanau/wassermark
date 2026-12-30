from itertools import combinations
import random

import pytest

from wassermark.meaning_boundary import columns, plan
from wassermark.meaning_protocol import read
from wassermark.meaning_text import Edit, SEED, _Profile, _pieces, apply, words


@pytest.mark.parametrize('protect',[True,False])
def test_border_linearization_with_alternatives_and_overlaps(protect):
    text='Сначала вместо сада появился луг. На заре мы ушли туда.'
    p=_pieces(text)
    rng=random.Random(1873)
    edits=[]
    for a in range(len(p.tokens)):
        for b in range(a,min(a+3,len(p.tokens))):
            if p.groups[a]!=p.groups[b]:break
            old=p.tokens[a:b+1]
            for j in range(3):
                new=['море','на','утро','туман','часто','небо'][rng.randrange(6)]
                if j==1:new=old[0]+' '+new
                if j==2:new+=' '+old[-1]
                if words(new)!=old:edits.append(Edit(p.starts[a],p.ends[b],new))
    profile=_Profile(p,protect,SEED)
    val=profile.value()
    width=38
    mask=(1<<width)-1
    choices,variants=columns(profile,edits,width)
    seen=0
    for i,j in combinations(range(len(choices)),2):
        c,d=choices[i],choices[j]
        e,f=variants[i],variants[j]
        if e.end>f.start:
            assert c.end>d.start
        if c.end<=d.start:
            merged=apply(text,[e,f])
            actual=_Profile(_pieces(merged),protect,SEED)
            assert actual.value()&mask==(val^c.delta^d.delta)&mask
            if e.end+1==f.start:seen+=1
    assert seen>20


@pytest.mark.parametrize('protect',[True,False])
def test_adjacency_requires_a_fixed_edge(protect):
    p=_pieces('У дома ждала собака. Рядом летали воробьи.')
    profile=_Profile(p,protect,SEED)
    edits=[Edit(0,6,'Возле дома'),Edit(0,6,'У здания'),
           Edit(7,19,'спала собака'),Edit(7,19,'ждала овчарка')]
    c,v=columns(profile,edits,66)
    assert len(v)==4
    assert c[0].end<=c[2].start and c[1].end>c[2].start
    assert c[1].end<=c[3].start
    assert c[0].end>c[1].start


def test_recover_with_public_reader():
    n=72
    sent=[f'Горожанин {i} долго ждал' for i in range(n)]
    text='. '.join(sent)+'.'
    edits=[]
    for s in sent:
        i=text.index(s)
        edits.extend([Edit(i,i+len(s),s.replace('долго','недолго')),
                      Edit(i,i+len(s),s.replace('ждал','отдыхал'))])
    for safe in [True,False]:
        msg='да'
        out=plan(text,msg,edits,protect=safe)
        assert out and out.edits and read(out.text).message==msg
        assert len({e.start for e in out.edits})==len(out.edits)
        assert plan(text,'',edits,protect=safe) is None
        assert plan(text,msg,[],protect=safe) is None
