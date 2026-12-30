"""Align different paraphrases locally, then retain only a single short span."""
from __future__ import annotations

from collections import Counter,defaultdict
from dataclasses import asdict,dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import random

from wassermark.meaning_editor import sentences,_LOCKED
from wassermark.meaning_text import Edit,WORD_RE,estimate,words,apply


def align(s,t):
    x,y=words(s),words(t)
    a,b=list(WORD_RE.finditer(s)),list(WORD_RE.finditer(t))
    if not min(len(x),len(y)):return
    if len(x)>1.8*len(y) or len(y)>1.8*len(x):return
    spans=list(_LOCKED.finditer(s))
    for op,i,j,k,l in SequenceMatcher(None,x,y,autojunk=False).get_opcodes():
        if op!='replace' or j-i>5 or l-k>6:continue
        if not i and k or j==len(x) and l!=len(y):continue
        if i and (not k or x[i-1]!=y[k-1]):continue
        if j<len(x) and (l==len(y) or x[j]!=y[l]):continue
        old,new=x[i:j],y[k:l]
        if any(c in x[:i]+x[j:] for c in set(new)-set(old)):continue
        if any(c in y[:k]+y[l:] for c in set(old)-set(new)):continue
        if set(old)==set(new):continue
        start,end=a[i].start(),a[j-1].end()
        if any(m.start()<end and m.end()>start for m in spans):continue
        orig=s[start:end]
        dest=t[b[k].start():b[l-1].end()]
        if any(not re.fullmatch('[А-ЯЁа-яё]+(?: [а-яё]+)*',q) for q in (orig,dest)):continue
        if (orig[0].isupper()!=dest[0].isupper() or
            (i and orig[0].isupper()) or any(c.isupper() for c in orig[1:]+dest[1:])):continue
        if (i and s[a[i-1].end():start]!=t[b[k-1].end():b[k].start()] or
            j<len(x) and s[end:a[j].start()]!=t[b[l-1].end():b[l].start()]):continue
        if re.search('[-–—]',s[max(0,start-1):start]+s[end:end+1]):continue
        yield Edit(start,end,dest,1,'aligned')


def parse(w,gpu=None):
    rows={}
    for part in ('beams','dev_beams'):
        for r in map(json.loads,(w/(part+'.jsonl')).read_text().splitlines()):
            rows[r['doc'],r['i']]=(r['s'],{'t5.'+str(j):v['s'] for j,v in enumerate(r['alts'])})
    for f in [w/'koutput/rewrites/outputs.jsonl',gpu]:
        if not f:continue
        for r in map(json.loads,f.read_text().splitlines()):
            doc,i,n=r['id'].split('/')
            if (doc,int(i)) not in rows or r['capped']:continue
            rows[doc,int(i)][1]['qwen.'+n]=r['text'].strip()
    return rows


def build(w,out,gpu=None):
    counts=[]
    audit=[]
    docs=defaultdict(list)
    for (doc,i),(s,variants) in sorted(parse(w,gpu).items()):
        # Confirm the reference is unchanged for every vote.
        docs[doc].append((s,variants))
    for doc,items in docs.items():
        text=json.loads((w/'bank2'/(doc+'.json')).read_text())['text']
        pos=0
        data=[]
        for i,(s,variants) in enumerate(items):
            offset=text.find(s,pos)
            if offset<0:raise ValueError((doc,i,'alignment'))
            pos=offset+len(s)
            edits=defaultdict(set)
            for name,t in variants.items():
                for e in align(s,t):
                    edits[e].add(name)
            for e,voters in edits.items():
                t5=sum(k.startswith('t5.') for k in voters)
                q=len(voters)-t5
                t=apply(s,[e])
                e=Edit(e.start+offset,e.end+offset,e.text,e.cost,e.kind)
                key=sha256((doc+str(i)+t).encode()).hexdigest()[:14]
                data.append((e,t5,q))
                audit.append(dict(id=key,doc=doc,i=i,s=s,t=t,edit=asdict(e),offset=offset,
                                  t5=t5,qwen=q,source=sorted(voters)))
        info=dict(id=doc,words=len(words(text)),trials={})
        for check in ('all','t5','qwen','agreement','t5repeat','qrepeat','repeat'):
            subset=[e for e,a,b in data if {'all':True,'t5':a,'qwen':b,
                    'agreement':a*b,'t5repeat':a>=2,'qrepeat':b>=2,'repeat':a+b>=2}[check]]
            info['trials'][check]=dict(candidates=len(subset),positions=len(set(e.start for e in subset)),
                                       bound=round(estimate(text,subset),3))
        counts.append(info)
        print(doc,info['words'],[v['positions'] for v in info['trials'].values()],flush=True)
    counts_path=out
    counts_path.write_text(json.dumps(counts,indent=2)+'\n')
    random.Random(118).shuffle(audit)
    name='stage2' if gpu else 'stage1'
    (w/(name+'-audit.json')).write_text(json.dumps(audit,ensure_ascii=False))
    (w/(name+'-blind.jsonl')).write_text(''.join(json.dumps({k:r[k] for k in ('id','s','t')},ensure_ascii=False)+'\n' for r in audit))


if __name__=='__main__':build(*map(Path,sys.argv[1:]))
