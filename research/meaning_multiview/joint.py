"""Cross-language constrained writing with the existing blind transition reader.

The view functions are private to the sender. They consume just one sentence
and return another string. No language ID or per-document state in the reader.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import json
import sys
import time

from wassermark.meaning_text import (_Profile,_pieces,words,Encoded,apply,SEED,CHECK,valid_message)
from wassermark.meaning_select import Choice,capacity,select
from wassermark.meaning_frame import serialize
from wassermark.meaning_protocol import read,Conflict
from wassermark.meaning_editor import sentences
from wassermark.meaning_style import conflict
from wassermark.word_payload import BinaryBasis
from .prepare import phrases,documents,read_cache,cachepath,all_edits,src_id


@dataclass
class Entry:
    left: int
    end: int
    deltas: tuple[int,...]
    changes: tuple
    cost: float


def neighbors(tokens):
    left,right=['']*len(tokens),['']*len(tokens)
    last=''
    for i,seq in enumerate(tokens):
        left[i]=last
        if seq:last=seq[-1]
    last=''
    for i in reversed(range(len(tokens))):
        right[i]=last
        if tokens[i]:last=tokens[i][0]
    return left,right


def project(doc,edits,views,*,key=SEED):
    items=list(phrases(doc,edits))
    if not items:raise ValueError('empty document')
    texts=[r[2] for r in items]
    data=[[view(t) for t in texts] for view in views]
    token=[[words(s) for s in seq] for seq in data]
    edges=[neighbors(seq) for seq in token]
    profiles=[_Profile(_pieces(' '.join(d)),False,key) for d in data]
    bases=[p.value() for p in profiles]
    assert words(doc['text'])==tuple(t for ts in token[0] for t in ts)
    moves=[]
    for i,_,s,options in items:
        for alt,changes in options[1:]:
            delta=[]
            start,end=i*2+1,i*2+2
            for j,view in enumerate(views):
                p=profiles[j]
                u=token[j][i]
                v=words(view(alt))
                if not u or not v:break
                before,after=edges[j][0][i],edges[j][1][i]
                if u[0]!=v[0]:
                    start=2*i
                    if i and not token[j][i-1]:break
                if u[-1]!=v[-1]:
                    end=2*i+3
                    if i+1<len(items) and not token[j][i+1]:break
                delta.append(p._links(before,u,after)^p._links(before,v,after))
            if len(delta)!=len(views) or not delta[0]:continue
            moves.append(Entry(start,end,tuple(delta),changes,sum(e.cost for e in changes)))
    return moves,bases


def join(deltas,n,mask):
    return sum((x&mask)<<(i*n) for i,x in enumerate(deltas))


def render(text,view):
    return ' '.join(view(s) for _,s in sentences(text))


def assessment(output,mail,key):
    got=read(output,key=key)
    if isinstance(got,Conflict):return 'conflict'
    if not got:return 'absent'
    if got.message!=mail:return 'wrong?' if got.tentative else 'wrong'
    return got.method


def constrained(doc,moves,bases,views,mail,*,key=SEED,selector=select):
    """Solve then check *all* normalized output texts, including external priorities."""
    if not valid_message(mail):raise ValueError('invalid')
    value,size=serialize(mail)
    n=size+CHECK
    mask=(1<<n)-1
    width=n*len(bases)
    target=join([x^(value<<CHECK) for x in bases],n,mask)
    options=[Choice(m.left,m.end,join(m.deltas,n,mask),m.cost) for m in moves]
    basis=BinaryBasis()
    rank=sum(int(bool(basis.add(e.delta,i))) for i,e in enumerate(options))
    cap=capacity(options)
    metrics=dict(bits=width,rank=rank,bound=round(cap,3),n=len(moves),payload=mail)
    if basis.reduce(target)[0] or cap+5<width:return metrics,None
    chosen=selector(options,target,width)
    if chosen is None:return metrics,None
    edits=tuple(sorted((e for i in chosen for e in moves[i].changes),key=lambda e:e.start))
    if not edits:return metrics,None
    text=apply(doc['text'],edits)
    result=Encoded(text,edits,False,width)
    checks=[assessment(text,mail,key)]
    for view in views[1:]:
        checks.append(assessment(render(text,view),mail,key))
    metrics.update(changes=len(edits),sentences=len(chosen),modes=checks,
                   dates=sum('year' in e.kind for e in edits),sha=src_id(text))
    if conflict(doc['text'],result):
        metrics['repetition']=True
        return metrics,None
    if not all(c in ('A','B','D') for c in checks):return metrics,None
    return metrics,result


def cached(w,channel,doc):
    remote=cachepath(w,'k'+channel,doc)
    if remote.exists():
        cache=read_cache(remote)
    else:
        cache=read_cache(cachepath(w,channel,doc))
        cache.update(read_cache(cachepath(w,channel+'-alt',doc)))
    return lambda s:cache[src_id(s)]


def run(w,output,count):
    bank=all_edits(w)
    out={}
    path=w/'joint_packets'
    path.mkdir(exist_ok=True)
    for doc in documents(w):
        t=time.monotonic()
        name=doc['id']
        opts=bank[name]
        views=[lambda s:s]+[cached(w,num,doc) for num in ('1','3')][:count-1]
        try:
            moves,bases=project(doc,opts,views)
        except KeyError:
            continue
        row={}
        for d in range(1,len(views)+1):
            # Recompute under fewer views, since conflicts also depend on them.
            unit=views[:d]
            mv,bs=(moves,bases) if d==len(views) else project(doc,opts,unit)
            cases=[]
            for mail in ('h','я','да','6wYqT2Zp','036cf7c6aea61b1f'):
                info,q=constrained(doc,mv,bs,unit,mail)
                info['success']=q is not None
                if q:
                    info['external']=[assessment(render(q.text,v),mail,SEED) for v in views[d:]]
                    (path/f'{name}-{d}-{mail}.txt').write_text(q.text)
                cases.append(info)
            row[str(d)]=cases
        print(name,[(k,v[0]['rank'],round(v[0]['bound']),''.join('+' if r['success'] else '-' for r in v)) for k,v in row.items()],round(time.monotonic()-t,1),flush=True)
        out[name]=row
        output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
