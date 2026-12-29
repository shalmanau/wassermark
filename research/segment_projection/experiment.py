"""Frozen lattice, fresh keys and a key-blind editor for S59."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
import resource
from time import process_time

import numpy as np
from scipy.special import ndtri

from research.fact_grouping.geometry import cuts, centered, critical, norm, signed_distance, unit
from research.fact_grouping.live_blind import HERE as FACTS, dump
from research.fact_grouping.live_paths import segments
from research.fact_grouping.run import ALPHAS, SEEDS, TRIALS
from research.fact_grouping.variable import keys
from research.fact_grouping.variable_mt import admitted
from research.semantic_s47.circle import length
from .kernel import Batch, GRID, HARMONICS, dense, points, rho


def counts(parts):
    if list(parts)!=segments(' '.join(parts)):
        raise ValueError('Changed public segmentation')
    return tuple(length(x) for x in parts)


def without_boundary(sizes):
    return [sizes[:j]+(sizes[j]+sizes[j+1],)+sizes[j+2:] for j in range(len(sizes)-1)]


def collect(doc):
    m,edges=admitted()[doc]
    mt=json.loads((FACTS/'live_mt.json').read_text())['translations']
    mt.update(json.loads((FACTS/'variable_more.json').read_text())['translations'])
    paths,words,en,de=[],[],[],[]
    for n in range(5,min(m,12)+1):
        for q in cuts(m,n):
            links=[(int(a),int(b-a)) for a,b in zip(q,q[1:])]
            if all(link in edges for link in links):
                phrases=[edges[p] for p in links]
                paths.append(tuple(q))
                words.append(phrases)
                en.append(counts(phrases))
                de.append(counts([mt[s] for s in phrases]))
    return Layout(doc,paths,words,en,de)


def indices(rows):
    a=np.full((len(rows),max(1,max(map(len,rows)))),-1,int)
    for i,ls in enumerate(rows):
        a[i,:len(ls)]=ls
    return a


@dataclass
class Layout:
    doc:int
    paths:list
    phrases:list
    en:list
    de:list

    def __post_init__(self):
        k=self.k=len(self.paths)
        if not k:
            raise ValueError('No complete path')
        self.used=len({t for row in self.phrases for t in row})
        self.fixed=int(np.argmin([np.sum((np.diff(row)-2)**2) for row in self.paths]))
        self.suborder=np.random.default_rng([59002,self.doc]).permutation(k)
        boundaries=[set(c[1:-1]) for c in self.paths]
        # The neighbouring path changes exactly one grouping of adjacent facts.
        self.neighbours=indices([[j for j,b in enumerate(boundaries) if len(a^b)==1] for a in boundaries])
        sizes=self.en+self.de
        first=2*k
        merges=[]
        for row in self.en:
            parts=without_boundary(row)
            merges.append(list(range(first,first+len(parts))))
            first+=len(parts)
            sizes.extend(parts)
        self.merges=indices(merges)
        self.sizes=sizes
        self.cuts=[points(p) for p in sizes]
        if None in self.cuts:
            raise ValueError('Grid collapse: count refusals explicitly before running')
        self.proj=Batch(self.cuts)
        if not np.all(self.proj.scale>0):
            raise ValueError('Degenerate matrix requires refusal')
        if not np.all(norm(self.proj.wave)>.999):
            raise ValueError('Degenerate harmonic control requires refusal')

    @cached_property
    def legacy_tables(self):
        tables={}
        for n in sorted(set(map(len,self.sizes))):
            i=np.array([i for i,s in enumerate(self.sizes) if len(s)==n])
            x=centered(np.log([self.sizes[j] for j in i]))
            if not np.all(norm(x)>1.e-10):
                raise ValueError('Degenerate previous signal')
            tables[n]=i,x,norm(x)
        return tables

    def legacy(self,raw,ids,alpha):
        # Sign of support encodes a clean hit. Pairs use the observed count.
        a=np.empty((len(ids),len(self.sizes)))
        for n,(ix,x,r) in self.legacy_tables.items():
            k=unit(centered(raw[n][ids]))
            a[:,ix]=signed_distance(k@x.T,r[None],critical(n,alpha))
        return a

    def profile(self):
        k=self.k
        lengths=self.proj.n[:k]
        usable=((self.proj.scale[:k]**2)/(lengths-1))
        graphs={'legal':self.neighbours,
                'merge':self.merges,
                'de':np.arange(k,2*k)[:,None]}
        output=dict(doc=self.doc,paths=k,used_phrases=self.used,
                    distinct_grids=len(set(self.cuts[:k])),
                    size_counts={int(n):int((lengths==n).sum()) for n in sorted(set(lengths))},
                    budget={int(b):len({p for j in self.suborder[:b] for p in self.phrases[j]})
                            for b in (8,32)},
                    isolated=int(((self.neighbours>=0).sum(axis=1)==0).sum()),
                    real_edges=int((self.neighbours>=0).sum()//2),
                    technical_merges=int((self.merges>=0).sum()),
                    removed_fraction=stats(1.-usable))
        for mode in ('constant','residual','harmonic'):
            avg=sum(dense(x,mode) for x in self.cuts[:k])/k
            mom=float(np.sum(avg**2))
            record=dict(mean_score_variance=mom,
                        off_diagonal=(k*mom-1)/(k-1))
            for metric,graph in graphs.items():
                averages=[]
                for i,row in enumerate(graph):
                    cuts_i=self.cuts[i]
                    if mode=='harmonic':
                        vals=[self.proj.wave[i]@self.proj.wave[j] for j in row if j>=0]
                    else:
                        vals=[rho(cuts_i,self.cuts[j],mode) for j in row if j>=0]
                    if vals:
                        averages.append(np.mean(vals))
                record[metric]=stats(averages)
            output[mode]=record
        return output


def stats(vals):
    if len(vals)==0:
        return None
    return dict(n=len(vals),mean=float(np.mean(vals)),minimum=float(np.min(vals)),
                maximum=float(np.max(vals)))


def tally(layout, scores, threshold, scope=None):
    k=layout.k
    if scope is None:
        chosen=np.argmax(scores[:,:k],axis=1)
    else:
        scope=np.sort(scope)
        chosen=scope[np.argmax(scores[:,scope],axis=1)]
    yes=scores>=threshold
    rows=np.arange(len(chosen))
    clean=yes[rows,chosen]
    mt=yes[rows,k+chosen]
    out={'issued':len(chosen),'en':int(clean.sum()),'de':int(mt.sum()),
         'both':int((clean&mt).sum())}
    for graph,name in ((layout.neighbours,'regroup'),(layout.merges,'merge')):
        ix=graph[chosen,:]
        avail=ix>=0
        count=avail.sum(axis=1)
        hits=np.sum(yes[rows[:,None],ix]&avail,axis=1)
        out[name+'_avg']=float(np.sum(hits*clean/np.maximum(count,1)))
        out[name+'_all']=int((clean&(hits==count)&(count>0)).sum())
        if name=='regroup':
            out['isolated']=int((count==0).sum())
    return out


def accumulate(dest,src):
    for k,v in src.items():
        dest[k]=dest.get(k,0)+v


def replay(layout,seed,batch=32):
    doc=layout.doc
    rng=np.random.default_rng([59001,doc,seed])
    phase=np.random.default_rng([59003,doc,seed])
    old={mode:keys(doc,seed,mode=='shared') for mode in ('independent','shared')}
    result={str(a):{} for a in ALPHAS}
    for offset in range(0,TRIALS,batch):
        ids=np.arange(offset,min(TRIALS,offset+batch))
        g=rng.normal(size=(len(ids),GRID,GRID))
        h=phase.normal(size=(len(ids),2*HARMONICS))
        raw,pure=layout.proj.score(g)
        harmonic=h@layout.proj.wave.T
        for a in ALPHAS:
            s=result[str(a)]
            z=ndtri(1-a)
            for name,signal in [('constant',raw),('residual',pure),('harmonic',harmonic)]:
                accumulate(s.setdefault(name,{}),tally(layout,signal,z))
            accumulate(s.setdefault('fixed',{}),tally(layout,pure,z,[layout.fixed]))
            if a==.01:
                for budget in (8,32):
                    accumulate(s.setdefault(f'first_{budget}',{}),
                               tally(layout,pure,z,layout.suborder[:budget]))
            for name,tables in old.items():
                accumulate(s.setdefault(name,{}),tally(layout,layout.legacy(tables,ids,a),0.))
    return result


def perform(doc):
    t=process_time()
    layout=collect(doc)
    profile=layout.profile()
    print(doc,profile,flush=True)
    by_seed={seed:replay(layout,seed) for seed in SEEDS}
    total={}
    for run in by_seed.values():
        for level,readers in run.items():
            for name,counts_ in readers.items():
                accumulate(total.setdefault(level,{}).setdefault(name,{}),counts_)
    # Replay of previous paths, choices and translation outcomes at both levels.
    previous=json.loads((FACTS/'variable_transfer.json').read_text())['docs'][str(doc)]
    for level in total:
        for name in ('independent','shared'):
            exp=previous[level][name]['metrics']
            obs=total[level][name]
            assert all(obs[x]==exp[x] for x in ('en','de','both'))
        print(doc,level,total[level],flush=True)
    print(doc,'CPU',process_time()-t,'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          flush=True)
    return dict(profile=profile,by_seed=by_seed,total=total)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('scores.json'))
    args=parser.parse_args()
    docs={doc:perform(doc) for doc in (3,15)}
    dump(args.out,dict(grid=GRID,seeds=SEEDS,trials=TRIALS,docs=docs))


if __name__=='__main__':
    main()
