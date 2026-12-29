"""Price-matched random vs structured city pairs. Single-word conflicts matter even when rare."""
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from wassermark import cities as c
from .trial import KEYS

N,S,M,_=c.TABLES[2]
START=c.OFFSETS[2]


def random_pairs(gen,k):
    a=gen.integers(k,size=M)
    b=gen.integers(k-1,size=M)
    return a,b+(b>=a)


def random_book(seed):
    gen=np.random.default_rng([634037,seed])
    a,b=random_pairs(gen,N)
    u,v=random_pairs(gen,S)
    return [tuple(map(int,row)) for row in zip(a+START,b+START,u+START+N,v+START+N,strict=True)]


def compare(book,seed):
    pairs=defaultdict(list)
    triples=defaultdict(list)
    for i,word in enumerate(book):
        w=sorted(word)
        for t in combinations(w,2):
            pairs[t].append(i)
        for t in combinations(w,3):
            triples[t].append(i)
    unsafe={i for ids in pairs.values() if len(ids)>1 for i in ids}
    erase={i for ids in triples.values() if len(ids)>1 for i in ids}
    collisions=Counter(len(ids) for ids in pairs.values())
    chosen=np.random.default_rng([634031,seed]).choice(M,size=4000,replace=False)
    gen=np.random.default_rng([634041,seed])
    counts=Counter()
    for i in chosen:
        w=book[i]
        counts['unsafe']+=int(i) in unsafe
        for j in range(4):
            keep=w[:j]+w[j+1:]
            assert i in triples[tuple(sorted(keep))]
            counts['erasure_unique' if len(triples[tuple(sorted(keep))])==1 else 'erasure_tie']+=1
            base,width=(START,N) if j<2 else (START+N,S)
            new=int(gen.integers(width-2))+base
            for old in sorted(w[0:2] if j<2 else w[2:4]):
                if new>=old:
                    new+=1
            assert base<=new<base+width and new not in w
            obs=tuple(sorted((*keep,new)))
            hits={k for t in combinations(obs,3) for k in triples.get(t,())}
            assert i in hits
            counts['replace_unique' if len(hits)==1 else 'replace_tie']+=1
    return dict(pairs=dict(collisions),unsafe=len(unsafe),erased_ambiguous=len(erase),n=M,test=dict(counts))


def run():
    data=[]
    for seed in KEYS:
        reader=c.CityReader(c.CityKey.demo(seed))
        structured=compare([reader.encode(16,i) for i in range(M)],seed)
        random=compare(random_book(seed),seed)
        row=dict(seed=seed,structured=structured,random=random)
        data.append(row)
        print(row,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    run()
