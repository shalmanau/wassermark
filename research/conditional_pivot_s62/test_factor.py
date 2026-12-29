import math

import numpy as np
from scipy.special import ndtr
from wassermark.lexical_pivot import M,sample_key
from wassermark.word_tracks import tail
from research.conditional_pivot_s62.factor import Factor,Field,Conditional,location,fisher,base,lower_shift


def test_conditional_law_and_score():
    # Test the whitening algebra against a full independent eigensystem.
    rng=np.random.default_rng(620041)
    n=21
    area=Factor({(str(i),i):rng.uniform(.1,2.) for i in range(n)})
    for k in (1,4,10,19):
        sel=rng.permutation(n)[:k]
        c=area.b[sel]
        h=math.sqrt(1.-c@c)
        raw=np.eye(n)[sel]
        rows=raw+c[:,None]*location(c@raw,area.b,h)
        vals,vectors=np.linalg.eigh(np.eye(k)-np.outer(c,c))
        full=(vectors@np.diag(1./np.sqrt(vals))@vectors.T)@(raw-np.outer(c,area.b))
        assert np.allclose(rows,full,atol=2.e-12)
        assert np.allclose(rows@area.b,0.,atol=2.e-12)
        assert np.allclose(rows@rows.T,np.eye(k),atol=2.e-12)
        g=rng.normal(size=(n,3000))
        v=Field(area,np.floor(M*ndtr(g)).astype(np.int64))
        assert v.valid.all()
        value,valid=v.score(sel)
        expect=fisher(rows@g).sum(0)
        assert valid and np.max(value-expect)<=1 and np.mean(value!=expect)<.001


def test_unknown_intervals():
    rng=np.random.default_rng(620042)
    a=rng.uniform(.02,1,10000)
    b=a+(1.-a)*rng.random(len(a))
    h=a+(b-a)*rng.random(len(a))
    bound=rng.normal(size=len(a))
    observed=rng.normal(size=len(a))
    z=location(bound+rng.random(len(a)),observed-rng.random(len(a)),h)
    assert np.all(lower_shift(bound,observed,a,b)<=z+1.e-12)


def test_atomic_edits():
    rng=np.random.default_rng(620043)
    vocab=list('abcdefg')
    symbols=[(a,ord(b)) for a in vocab for b in vocab]
    profile=Factor({e:rng.uniform(.1,2.) for e in symbols[::2]})
    funcs=[sample_key(rng.bytes(32)) for _ in range(16)]
    view=profile.from_functions(funcs)
    table=Conditional(view,lambda event:np.array([f(event) for f in funcs]))
    def edges(s):
        return [(a,ord(b)) for a,b in zip(s,s[1:])]
    for seq in ('abababaab','aaabaaaa','abcdeffffg','acggbbeedabfbdef'):
        output=table.evaluate(seq,edges(seq))
        n,total=table.detect(edges(seq))
        assert np.array_equal(output['clean'][n],total)
        def p(size,s):
            return np.array([tail(size,int(x)) for x in s])
        caps={k:np.maximum.reduce([p(q,v) for q,v in rows.items()]) for k,rows in output.items()}
        for i in range(len(seq)+1):
            trials=[('ins',seq[:i]+u+seq[i:]) for u in vocab]
            if i<len(seq):
                trials+=[('sub',seq[:i]+u+seq[i+1:]) for u in vocab]
                trials.append(('del',seq[:i]+seq[i+1:]))
            for kind,new in trials:
                assert np.all(p(*table.detect(edges(new)))<=caps[kind]+1.e-13)


def test_cutoffs_and_refusal():
    profile=Factor({('a',1):1,('b',2):2})
    field=Field(profile,[[M//2,0],[M//2,M-1]])
    assert field.valid.tolist()==[True,False]
    assert not field.score([0,1])[1]
    assert base([0,M-1])[0]==0
    table=Conditional(field,lambda e:np.array([M-1,M-1]))
    assert table.detect([('a',1),('b',2)]*5)[1].tolist()==[0,0]
    assert table.detect([('x',1)]*9)[1][1]==0


def test_sparse_including_empty_text():
    from scipy.sparse import csr_matrix
    from research.conditional_pivot_s62.control import score_many
    rng=np.random.default_rng(620411)
    profile=Factor({(str(i),i):1. for i in range(32)})
    field=Field(profile,rng.integers(1,M-1,size=(32,8)))
    mask=rng.random((375,32))<.25
    mask[0::11]=False
    mask[90:198]=False
    old,new=score_many(field,csr_matrix(mask.astype(np.int32)))
    for i,row in enumerate(mask):
        idx=np.flatnonzero(row)
        assert np.array_equal(old[i],base(field.raw[idx]).sum(axis=0))
        assert np.array_equal(new[i],field.score(idx)[0])
