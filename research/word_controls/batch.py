"""Rescore each distinct token pair once per language and map. CPU only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from scipy.special import ndtr,ndtri
import torch

from research.clock_race.controls import KGW,AdjacentRace,null_mass
from research.false_positive.prepare import digest
from research.word_boundary.workload import KEYS as RU
from research.word_boundary_en.workload import KEYS as EN
from research.word_calibration.compute import KEYS as RU_ALL
from wassermark.prose_generate import vocabulary
from wassermark.prose_token import VOCAB
from wassermark.word_tracks import TrackReader,tail
from wassermark.word_track_race import TrackRace

HERE=Path(__file__).parent
KEYS={'ru':RU,'en':EN}
LEVELS=(.01,.001)


def get(root,lang):
    src=HERE if lang=='en' else HERE.parent/'word_calibration'
    assert (root/'data.json').read_bytes()==(src/'data.json').read_bytes()
    spec=json.loads((root/'data.json').read_bytes())
    for name,g in spec['groups'].items():
        p=root/(name+'.json')
        assert digest(p)==g['sha']
        items=json.loads(p.read_bytes())
        assert len(items)==2*spec['half']
        yield name,[row[1] for row in items]


def split(items):
    bags=[]
    laws=[]
    for ids in items:
        pairs=sorted(set(zip(ids,ids[1:])))
        assert pairs and all(0<=a<VOCAB and 0<=b<VOCAB for a,b in pairs)
        bags.append(np.fromiter((a<<32|b for a,b in pairs),dtype=np.int64,count=len(pairs)))
        blocks=Counter(a for a,b in pairs)
        masses=np.ones(1)
        for width in blocks.values():
            masses=np.convolve(masses,null_mass(width,VOCAB))
        laws.append(masses)
    starts=np.cumsum([0]+[len(b) for b in bags])
    unique,ids=np.unique(np.concatenate(bags),return_inverse=True)
    return unique,ids.reshape(-1),starts,laws


def seedmap(k):
    return np.random.default_rng([8,k]).bytes(32)


def paired(tokens,samples,out,lang):
    num=len(tokens)
    start=time.perf_counter()
    edges,inv,starts,laws=split(tokens)
    print("table",num,len(edges),len(inv),round(time.perf_counter()-start,1),flush=True)
    prev=edges>>32
    nxt=edges&0xffffffff
    contexts,pos=np.unique(prev,return_index=True)
    pos=np.append(pos,len(edges))
    result={}
    for key in KEYS[lang]:
        dest=out/(lang+'-'+str(key)+'.npz')
        if dest.exists():
            print("reuse",dest.name,flush=True)
            continue
        model=KGW(key)
        flags=np.empty(len(edges),dtype=np.bool_)
        for i,k in enumerate(contexts):
            zone=slice(pos[i],pos[i+1])
            flags[zone]=model.mask(int(k)).numpy()[nxt[zone]]
            if (i+1)%20000==0:
                print(lang,key,i+1,len(contexts),round(time.perf_counter()-start,1),flush=True)
        hits=np.add.reduceat(flags[inv],starts[:-1])
        kgw=np.array([min(1.,float(law[h:].sum())) for h,law in zip(hits,laws,strict=True)])
        ctrl=AdjacentRace(seedmap(key),np.random.default_rng(42))
        values=np.fromiter((ctrl.race.event(struct.pack('<II',int(a),int(b)),0)
                            for a,b in zip(prev,nxt,strict=True)),dtype=np.float64,count=len(edges))
        z=ndtri(np.clip(np.exp(-values),1.e-300,np.nextafter(1.,0.)))[inv]
        clock=np.array([float(ndtr(-z[a:b].sum()/math.sqrt(b-a))) for a,b in zip(starts[:-1],starts[1:])])
        err=[0.,0.]
        for j in samples:
            for i,(real,fast) in enumerate(((model.detect(tokens[j])["pairs"],kgw[j]),
                                             (ctrl.detect(tokens[j])["direction"],clock[j]))):
                err[i]=max(err[i],abs(real-fast))
                assert err[i]<=1.e-10 and all((real<=t)==(fast<=t) for t in LEVELS)
        print(lang,key,len(samples),err,round(time.perf_counter()-start,1),flush=True)
        tmp=dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,kgw=kgw,clockmark=clock,error=err)
        tmp.replace(dest)
        result[key]=err
    return result


def batch(lang,source,tokenizer,out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    tok=vocabulary(tokenizer)
    items=[]
    checks=[]
    for name,rows in get(source,lang):
        n=len(rows)
        checks.extend(len(items)+i for i in [0,n//2,n-1])
        items.extend(tok.encode(t,add_special_tokens=False).ids for t in rows)
        print(lang,name,len(items),flush=True)
    paired(items,checks,out,lang)


def rim(source,tokenizer,out):
    out.mkdir(exist_ok=True,parents=True)
    tok=vocabulary(tokenizer)
    readers=[TrackReader(TrackRace(tok,seedmap(k)),mode="rim1") for k in EN]
    arrays={}
    for name,docs in get(source,'en'):
        scores=np.ones((len(docs),len(readers)))
        for i,text in enumerate(docs):
            words,points=readers[0].rows(text)
            n=sum(p.size for p in points)
            assert words>=30 and n==words-2
            for j,r in enumerate(readers):
                scores[i,j]=tail(n,sum(map(r.score,points)),r.scale)
                if i%500==0 or i==len(docs)-1:
                    assert scores[i,j]==r.detect(text)
        arrays[name]=scores
        print(name,len(scores),flush=True)
    np.savez_compressed(out/'en-rim.npz',**arrays)


def join(source,out,lang):
    sizes={n:len(records) for n,records in get(source,lang)}
    vectors={}
    path=out/"en-rim.npz" if lang=='en' else HERE.parent/"word_boundary/scores.npz"
    with np.load(path,allow_pickle=False) as data:
        for name,n in sizes.items():
            idx=[RU_ALL.index(k) for k in RU] if lang=='ru' else list(range(3))
            vectors[name+"_rim1"]=data[name][:,idx]
            assert vectors[name+"_rim1"].shape==(n,3)
    for i,k in enumerate(KEYS[lang]):
        with np.load(out/(lang+'-'+str(k)+'.npz'),allow_pickle=False) as data:
            vectors['err_'+str(k)]=data['error']
            for rule in ("kgw","clockmark"):
                off=0
                for name,n in sizes.items():
                    a=vectors.setdefault(name+"_"+rule,np.empty((n,3)))
                    a[:,i]=data[rule][off:off+n]
                    off+=n
                assert len(data[rule])==off
    dest=HERE/(lang+'.npz')
    np.savez_compressed(dest,**vectors)
    print(lang,dest.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["controls","rim","join"])
    p.add_argument("lang",choices=["en","ru"])
    p.add_argument("source",type=Path)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if a.task=="controls":
        batch(a.lang,a.source,a.tokenizer,a.out)
    elif a.task=="rim":
        assert a.lang=='en'
        rim(a.source,a.tokenizer,a.out)
    else:
        join(a.source,a.out,a.lang)
