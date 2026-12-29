"""Small complete checks before running the archived data."""
from types import SimpleNamespace

import numpy as np

from research.quality_s67.level import distribution
from research.quality_s67.observe import evaluate, first_ids, labels_for, variants


def test_retired_repeats_and_continuations():
    a=('a',(1,))
    b=('a',(2,))
    c=('a',(2,3))
    d=('x',(4,))
    labels,active,mass,s,fresh=labels_for([a,b,a,c,None,d],np.ones(6)/6,{b},{d:.12})
    assert list(labels)==[1,0,1,0,0,2]
    assert active==[a,d]
    assert mass[None]==1/3 and mass[a]==1/3
    assert list(fresh)==[False,True,False]
    assert list(s)==[0.,0.,.12]


def test_gate_and_frozen_aliases():
    z=np.array([2.,1.,.4,-3.,-4.])
    q,r=distribution(z,.5),distribution(z,.75)
    history=np.array([0.,0.,0.,.2])
    fresh=np.array([False,True,True,False])
    labels=np.array([1,2,1,3,0])
    style=np.array([True,True,False,True,True])
    free,main=evaluate(z,r,labels,fresh,style,history,history,False)
    assert list(main)==[True,True,False,False,False]
    assert free['box_TV']>0 and free['box_protected_l1']==0
    assert free['box_18']>free['cold_18']
    locked,main=evaluate(z,r,labels,fresh,style,history,history,True)
    assert not main.any()
    assert locked['box_TV']==0 and locked['box_18']==free['cold_18']
    assert locked['box_open_18']==free['box_18']
    out=variants(q,r,labels,np.array([True,False,False,False,False]),False)
    assert all(np.array_equal(v,q) for v in out.values())


def test_no_active_ids_and_unknown_prefix():
    z=np.array([40.,.4,0.])
    r=distribution(z,.75)
    counts,main=evaluate(z,r,np.zeros(3,dtype=int),np.array([False]),np.ones(3,bool),
                         np.zeros(1),np.zeros(1),True)
    assert not main.any()
    assert counts['cold_18']==0 and counts['box_35']==0 and counts['box_TV']==0


def test_shape_follows_lexical_bpe_and_mutation_bounds():
    rng=np.random.default_rng([67,42])
    for _ in range(90):
        z=rng.normal(size=16)*6.
        r=distribution(z,.75)
        labels=np.array([0,1,2,3,4,5,6,7]*2)
        rng.shuffle(labels)
        history=rng.random(8)*(rng.random(8)>.6)
        history[0]=0
        fresh=history==0
        fresh[0]=False
        style=rng.random(len(z))>.25
        out,_=evaluate(z,r,labels,fresh,style,history,history/2,False)
        assert out['box_18']>=out['cold_18']-1.e-12
        assert out['flat_18']>=out['box_18']-1.e-12
        assert abs(out['box_protected_l1']) < 1.e-15


def test_byte_offsets_for_mixed_scripts_and_word_continuation():
    ids=[0,1,2,3]
    x=['ток',' an','gle','да']
    tok=SimpleNamespace(decode=lambda *args,**kwargs:''.join(x),
                        id_to_token=lambda i:'x'*len(x[i].encode()))
    spans=first_ids(tok,dict(ids=ids,partial=False),['ток','angle','да'])
    assert dict(spans)=={0:[0],1:[1],3:[2]}
