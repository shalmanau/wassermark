from itertools import combinations

import numpy as np
from scipy.special import betainc, gammaincinv
from wassermark.lexical_pivot import M,sample_key
from wassermark.word_tracks import tail
from research.conditional_pivot_s62.factor import Factor,Conditional
from research.conditional_pivot_s62.beta.radial import Radial,stretch,points
from research.conditional_pivot_s62.beta.partition import Partition,partition


def test_partition():
    a=np.stack([[1.,(i+5.)%13.] for i in range(13)])
    p=partition(a,limit=4)
    assert p==[[8,9,10],[0,11,12],[1,2,3],[4,5,6,7]]
    assert partition(np.ones((21,3)),limit=12)==[list(range(10)),list(range(10,21))]


def test_stretch():
    x=np.r_[np.linspace(0.,1.e-7,50),np.linspace(.001,.995,400),1.-np.logspace(-3,-15,32)]
    for m in range(2,34):
        for k in range(1,m):
            y=stretch(k,m,x)
            assert np.all(np.diff(y)>=-1.e-9)
            # Compare to direct lower-tail oracle away from both singularities.
            p=betainc(k,m-k,x)
            ok=(p<.99999)&(p>1.e-6)&(x>1.e-8)
            assert np.allclose(gammaincinv(k,p[ok]),y[ok]*x[ok],rtol=1.e-10)


def test_law():
    rng=np.random.default_rng(625291)
    a=Factor({(str(i),i):1. for i in range(7)})
    b=Partition(a,[[0,1,2,3],[4,5,6]])
    u=rng.random((9,12000))
    raw=(u*M).astype(np.int64)
    v=Radial(b,raw[:7],raw[7:])
    z=-np.log1p(-u)
    for k in range(1,5):
        val,ok=v.score(range(k))
        s=z[:k].sum(0)
        t=z[:4].sum(0)+z[7]
        p=betainc(k,5-k,s/t)
        radius=gammaincinv(k,p)
        expected=z[:k]*(radius/s)
        target=points(expected).sum(0)
        assert ok and np.array_equal(val,target)
        assert abs(np.corrcoef(val,t)[0,1])<.032
        assert np.max(np.abs(np.mean(expected,axis=1)-1.))<.035
        assert np.max(np.abs(np.corrcoef(np.vstack((expected,t)))-np.eye(k+1)))<.035


def test_worst_matches_oracle():
    rng=np.random.default_rng(625293)
    p=Factor({(str(i),i):1. for i in range(10)})
    bins=Partition(p,[[0,1,2,3],[4,5,6],[7,8,9]])
    vals=rng.integers(1,M-1,size=(13,40))
    table=Radial(bins,vals[:10],vals[10:])
    for active in ([],[1,2],[8,7,5,3],[0,1,2,3,7,9],[3,4,0,9,7,2,6,5,1]):
        free=[i for i in range(10) if i not in active]
        options=[]
        for budget in (0,1,2):
            for added in combinations(free,budget):
                val,_=table.score(active+list(added))
                options.append(val)
            got,_=table.score(active,budget)
            assert np.array_equal(got,np.min(options,axis=0))


def test_edit_oracle():
    rng=np.random.default_rng(625292)
    vocab=list('abcdefg')
    symbols=[(a,ord(b)) for a in vocab for b in vocab]
    p=Factor({e:1. for e in symbols[::2]})
    profile=Partition(p,[list(range(12)),list(range(12,len(p.labels)))])
    funcs=[sample_key(rng.bytes(32)) for _ in range(16)]
    view=Radial(profile,p.from_functions(funcs).raw,profile.extras(16,651))
    table=Conditional(view,lambda event:np.array([f(event) for f in funcs]))
    def edges(s):
        return [(a,ord(b)) for a,b in zip(s,s[1:])]
    for seq in ('abababaab','aaabaaaa','abcdeffffg','acggbbeedabfbdef'):
        output=table.evaluate(seq,edges(seq))
        n,total=table.detect(edges(seq))
        assert np.array_equal(output['clean'][n],total)
        def pvalue(size,s):
            return np.array([tail(size,int(x)) for x in s])
        caps={k:np.maximum.reduce([pvalue(q,v) for q,v in rows.items()]) for k,rows in output.items()}
        for i in range(len(seq)+1):
            trials=[('ins',seq[:i]+u+seq[i:]) for u in vocab]
            if i<len(seq):
                trials+=[('sub',seq[:i]+u+seq[i+1:]) for u in vocab]
                trials.append(('del',seq[:i]+seq[i+1:]))
            for kind,new in trials:
                assert np.all(pvalue(*table.detect(edges(new)))<=caps[kind]+1.e-13)


def test_sparse_matches_direct():
    from scipy.sparse import csr_matrix
    from research.conditional_pivot_s62.beta.batch import Intersections
    from research.conditional_pivot_s62.factor import base
    rng=np.random.default_rng(620551)
    profile=Factor({(str(i),i):1. for i in range(24)})
    bins=Partition(profile,[list(range(0,12)),list(range(12,21)),list(range(21,24))])
    field=Radial(bins,rng.integers(1,M-1,size=(24,8)),bins.extras(8,62552))
    mask=rng.random((181,24))<.2
    mask[0::11]=False
    mask[4::19]=True
    old,new=Intersections(csr_matrix(mask.astype(np.int32)),bins).score(field)
    for i,row in enumerate(mask):
        idx=np.flatnonzero(row)
        assert np.array_equal(old[i],base(field.raw[idx]).sum(axis=0))
        assert np.array_equal(new[i],field.score(idx)[0])
