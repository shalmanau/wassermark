"""Language-model comparisons and local variants on the fixed S91 examples."""
from __future__ import annotations
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import math
import random

from research.meaning_transfer.compare import load
from wassermark.meaning_editor import Proposal,local_edit
from wassermark.meaning_text import words,WORD_RE

TOKEN=re.compile(r"\w+(?:-\w+)*|[^\s]")
WORD=re.compile(r"[а-яё]+",re.I)


def top(work):
    rows=list(load(work))
    big={ix:(b-a,c-a,b-c) for ix,a,b,c in map(json.loads,(work/'large/scores.jsonl').read_text().splitlines())}
    for r in rows:
        a,b,d=big['j/'+str(r['id'])]
        r.update(large=a,reverse=b,asym=d,mix=r['t5']+a)
    scores={}
    for k in ('t5','large','mix','asym','reverse'):
        r=sorted(rows,key=lambda x:-x[k])[:100]
        scores[k]=dict(both=sum(x['same']>0 and x['smooth']>0 for x in r),
                       smooth=sum(x['smooth']>0 for x in r),same=sum(x['same']>0 for x in r),
                       ids=[x['id'] for x in r])
    return dict(n=len(rows),top100=scores)


def candidates(s,t):
    """Take a bounded edit surrounded by matching tokens. Never concatenate free outputs."""
    if words(s)==words(t):return
    if Counter(words(s))==Counter(words(t)):
        ed=local_edit(s,t,0,'equal-bag',1.25)
        if ed:yield t,ed
        return
    a,b=[list(TOKEN.finditer(q)) for q in (s,t)]
    x,y=[[m.group().lower().replace('ё','е') for m in r] for r in (a,b)]
    for op,i,j,k,l in SequenceMatcher(None,x,y,autojunk=False).get_opcodes():
        if op!='replace' or max(j-i,l-k)>4:continue
        if not ((i==k==0 or i*k and x[i-1]==y[k-1]) and
                (j==len(x) and l==len(y) or (j<len(x) and l<len(y) and x[j]==y[l]))):continue
        if not all(WORD.fullmatch(m.group()) and (m.group().islower() or not m.start())
                   for m in a[i:j]+b[k:l]):continue
        z=s[:a[i].start()]+t[b[k].start():b[l-1].end()]+s[a[j-1].end():]
        ed=local_edit(s,z,0,'local',1.)
        if ed:yield z,ed


def extract(work):
    source=list(map(json.loads,(work/'judge.jsonl').read_text().splitlines()))
    known={(r['s'],r['t']) for r in source}
    docs=defaultdict(Counter)
    pairs={}
    for mode,j,alts in map(json.loads,(work/'large/beams.jsonl').read_text().splitlines()):
        ix=int(j.split('/')[1])
        row=source[ix]
        s=row['s']
        doc=docs[row['doc']]
        if not mode:doc['words']+=len(words(s))
        doc['generated']+=len(alts)
        for rank,t in enumerate(alts):
            if words(s)==words(t):doc['identical']+=1
            for z,e in candidates(s,t):
                if (s,z) in known:doc['overlap']+=1;continue
                if (ix,z) not in pairs:
                    pairs[ix,z]=Proposal(s,z,e,0,'lex' if e.kind=='local' else 'order',
                        dict(id=ix,doc=row['doc'],times=0,local=0,weight=0.,rank=100,mode=Counter()))
                r=pairs[ix,z]
                r.meta['times']+=1
                r.meta['local']+=int(t==z)
                r.meta['weight']+=(1 if not mode else .25)/(rank+1)**.5
                r.meta['mode'][mode]+=1
                r.meta['rank']=min(r.meta['rank'],rank+mode*12)
    return list(pairs.values()),docs


def run(work,output):
    from wassermark.meaning_models import Models
    report=top(work)
    variants,docs=extract(work)
    keep=[]
    for r in variants:
        d=docs[r.meta['doc']]
        d[r.edit.kind]+=1
        if r.meta['times']>=3 and (r.meta['local'] or r.meta['mode'][0]>=2):
            d['repeated']+=1
            keep.append(r)
    print('variants',len(variants),'retained',len(keep),flush=True)
    model=Models(work/'runtime',threads=1)
    model.compare(keep)
    def score(r):
        return r.fluency*.5+math.log(.1+r.meta['weight'])+.55*math.log(1+r.meta['local'])
    trial=sorted(keep,key=score,reverse=True)[:170]
    model.conditional(trial)
    def grade(r):
        if r.mode=='lex':
            return .55*score(r)+.7*r.direct+.30*r.reverse
        return .55*score(r)+.7*r.direction
    seen=set()
    selected=[]
    for r in sorted(trial,key=grade,reverse=True):
        if r.meta['id'] in seen:continue
        seen.add(r.meta['id'])
        selected.append(r)
        docs[r.meta['doc']]['sample']+=1
    random.Random(1020043).shuffle(selected)
    grades=[]
    pairs=[]
    for i,r in enumerate(selected):
        ix=f'L{i:03d}'
        pairs.append(dict(id=ix,source=r.s,alternative=r.t))
        grades.append(dict(id=ix,sentence=r.meta['id'],doc=r.meta['doc'],kind=r.edit.kind,
                           sha256=sha256(r.t.encode()).hexdigest(),support=r.meta['times'],isolated=r.meta['local'],
                           score=round(grade(r),4)))
    report.update(documents=docs,n_raw=len(variants),kept=len(keep),n_trial=len(trial),sample=grades)
    (work/'large/grade.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2))
    print('sample',len(grades),flush=True)
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
