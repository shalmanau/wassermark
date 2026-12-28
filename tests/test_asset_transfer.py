from itertools import product

import numpy as np
import pytest

from research.asset_transfer.audit import sample, summarize
from research.asset_transfer.capacity import masses, bounds, make_reader
from research.asset_transfer.data import valid, constraints
from research.asset_transfer.encode import Menu, affine, solve, encode
from research.word_payload.pilot import CASES


def test_planes():
    assert affine((0,1,2,4)) is None
    assert affine((5,7,9,11))==(5,(2,12))
    assert affine((31,))==(31,())
    assert len(affine(tuple(range(16,24)))[1])==3
    assert affine((0,1,2)) is None


def test_masses_match_all_choices():
    r=make_reader(2027)
    a=[[1,4],[6,0,8],[30],[1,2,3,7]]
    brute=np.zeros(1<<r.header,dtype=int)
    for z in product(*a):
        brute[r.observation(z)&r.tag]+=1
    assert np.array_equal(masses(r,a),brute)
    assert bounds(2,29,10,5)==(0.,0.)
    assert bounds(20,37,10,0)==(0.,0.)
    assert bounds(20,37,10,2**27)[0]==pytest.approx(.5)
    assert masses(r,[list(range(9))]*24).sum()==9**24


def test_affine_subsets_and_writer():
    r=make_reader(2027)
    opts=[]
    for i in range(20):
        row={}
        keys=[((j<<(i%5)) | (j>>(5-i%5)))&31 for j in range(8)]
        for j in range(1200):
            s=f"The choice at place {i} is option {chr(97+j//26)}{chr(97+j%26)}."
            row.setdefault(r.symbol(s),s)
            if set(keys)<=row.keys():
                break
        opts.append({k:row[k] for k in keys})
    patches=[Menu(r,i,row).best[0] for i,row in enumerate(opts)]
    for label,z in solve(r,patches,CASES):
        assert len(z)==20 and all(k in row for k,row in zip(z,opts,strict=True))
        target,w=r.center(label[1],label[0])
        assert r.observation(z)&((1<<w)-1)==target
    result=encode(r,opts,CASES,2027,0,limit=1)
    assert len(result)==len(CASES)
    for label,(n,text) in result.items():
        assert n==1 and all(t in row.values() for row,t in zip(opts,text,strict=True))
        text[2]='One whole sentence is now different.'
        z=r.decode(' '.join(text))
        assert z.detected and (z.bits,z.value)==label
    with pytest.raises(ValueError):
        encode(r,opts,CASES,2027,1,algorithm='not-a-method')
    assert encode(r,opts,CASES,2027,1,limit=0)=={}


def test_controls_and_blind_grades():
    assert valid('One whole sentence is here.')
    assert not valid('One whole sentence. Another whole sentence.')
    assert constraints('There was no water in 1990.')==(['1990'],True)
    base=[{'all':[str(i)]} for i in range(10)]
    assert set(sample(base,[str(i) if i<6 else 'a' for i in range(10)],5))==set(range(6,10))
    result=summarize([[1,2,0,0],[1,3,0,1]],['22 11','02 22'])
    assert result['gate'] and result['selected_only']==2
    assert result['held']['contradiction']==1 and result['blocks']==1
    with pytest.raises(ValueError):
        summarize([[1,2,0,0]],['22 33'])
    with pytest.raises(ValueError):
        summarize([[1,2,0,0]],[])
