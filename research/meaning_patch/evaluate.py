"""Parse independent natural-language patches, discard malformed spans, prepare a blind audit."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import random

from wassermark.meaning_editor import local_edit, sentences, _LOCKED
from wassermark.meaning_text import Edit, apply, estimate, words
from research.meaning_teacher.evaluate import send
from wassermark.meaning_text import SEED
from .pack import tasks

HERE=Path(__file__).parent
NUMBERED=re.compile(r'^\s*(?:(?:\d+[).]|[*•-])\s+)?')
SPLIT=re.compile(r'\s*(?:=>|→|->)\s*')
CASE=re.compile(r'(?<!\w)[А-ЯЁA-Z][а-яёА-ЯЁA-Za-z-]*')


def edits(orig,offset,raw,task):
    """No additional model calls or second pass over failed responses."""
    spans=[m.span() for m in _LOCKED.finditer(orig)]
    rows=raw.splitlines()
    for line in rows[:4]:
        parts=SPLIT.split(NUMBERED.sub('',line))
        if len(parts)!=2:continue
        old,new=(v.strip(' «»"“”').strip() for v in parts)
        if not (1<=len(words(old))<=12 and 1<=len(words(new))<=12):continue
        hits=list(re.finditer(r'(?<!\w)'+re.escape(old)+r'(?!\w)',orig))
        if len(hits)!=1 or not re.fullmatch(r'[а-яёА-ЯЁa-zA-Z, —–-]+',new):continue
        a,b=hits[0].span()
        if any(start<b and a<end for start,end in spans):continue
        if not all(v[0].isalpha() and v[-1].isalpha() for v in (old,new)):continue
        if any(ch.isdigit() for ch in old):continue
        if a==0 and old[0].isupper()!=new[0].isupper():continue
        if CASE.findall(old if a else old[1:])!=CASE.findall(new if a else new[1:]):continue
        if task==1 and Counter(words(old))!=Counter(words(new)):continue
        after=orig[:a]+new+orig[b:]
        e=local_edit(orig,after,offset,'patch',1.0)
        if not e:continue
        yield e,after


def digest(s):
    return sha256(s.encode('utf8')).hexdigest()


def lines(orig,offset,raw,task,cut):
    chunks=raw.splitlines()
    if cut and not raw.endswith(('\r','\n')):chunks=chunks[:-1]
    for line in chunks[:4]:
        parts=SPLIT.split(NUMBERED.sub('',line.strip()))
        if len(parts)==2:
            yield from edits(orig,offset,line,task)
            old,new=parts
            if orig.count(old)==1 and old:after=orig.replace(old,new,1)
            else:after=new
        else:after=parts[0]
        if not orig or not after or orig[-1]!=after[-1] or orig[-1] not in '.!?…»':continue
        e=local_edit(orig,after,offset,'patch',1.0)
        if not e:continue
        old=orig[e.start-offset:e.end-offset]
        if any(c.isdigit() for c in old+e.text):continue
        if not re.fullmatch(r'[а-яёА-ЯЁa-zA-Z, —–-]+',e.text):continue
        if not (1<=len(words(old))<=12 and 1<=len(words(e.text))<=12):continue
        if CASE.findall(orig[1:])!=CASE.findall(after[1:]):continue
        if task==1 and Counter(words(old))!=Counter(words(e.text)):continue
        if any(m.start()<e.end-offset and e.start-offset<m.end() for m in _LOCKED.finditer(orig)):continue
        yield e,after


def build(w,gpu,work,expanded=False,folder=HERE):
    work.mkdir(exist_ok=True,parents=True)
    index={r['id']:r for r in tasks(w/'dev.json')}
    outputs=list(map(json.loads,gpu.read_text().splitlines()))
    if len(outputs)!=len(index) or {r['id'] for r in outputs}!=index.keys():raise ValueError('incomplete')
    docs={row['id']:row['text'] for row in json.loads((w/'dev.json').read_text())}
    counts=Counter()
    pool=defaultdict(list)
    refs={}
    for row in sorted(outputs,key=lambda r:r['id']):
        doc,i,task=row['id'].split('/')
        offset,s=list(sentences(docs[doc]))[int(i)]
        counts['sent']+=1
        counts['capped']+=int(row['capped'])
        if row['capped'] and not expanded:continue
        accepted=list(lines(s,offset,row['text'],int(task),row['capped']) if expanded else
                      edits(s,offset,row['text'],int(task)))
        counts['nonempty']+=bool(accepted)
        counts['total']+=len(accepted)
        for e,t in accepted:
            uid=digest(doc+'\n'+str(offset)+'\n'+t)[:16]
            pool[uid].append(int(task))
            refs[uid]=dict(uid=uid,doc=doc,i=int(i),offset=offset,s=s,t=t,edit=asdict(e))
    per_doc=[]
    by_position=defaultdict(list)
    for k,row in refs.items():
        by_position[row['doc'],row['edit']['start'],row['edit']['end']].append(k)
    for doc,text in docs.items():
        choices=[Edit(**r['edit']) for r in refs.values() if r['doc']==doc]
        ranges={(e.start,e.end) for e in choices}
        pkt=send(text,choices,'h',SEED)
        per_doc.append(dict(id=doc,n=len(choices),spans=len(ranges),
                           bound=round(estimate(text,choices),4),raw=bool(pkt),edits=len(pkt.edits) if pkt else 0))
    counts.update(unique=len(pool),positions=len(by_position))
    ordered=sorted((rank,digest(k),k) for ids in by_position.values()
                   for rank,k in enumerate(sorted(ids,key=digest)))
    take=len(pool) if len(pool)<=450 else 400
    subset=[k for _,_,k in ordered[:take]]
    random.Random(124).shuffle(subset)
    with (work/'blind.jsonl').open('w') as f:
        for i,k in enumerate(subset):
            r=refs[k]
            print(json.dumps(dict(id=i,before=r['s'],after=r['t']),ensure_ascii=False),file=f)
    work.joinpath('private.json').write_text(json.dumps(dict(refs=refs,pool=pool,subset=subset),ensure_ascii=False))
    result=dict(counts=counts,documents=per_doc,assessed_sample=take,sha256=sha256((work/'blind.jsonl').read_bytes()).hexdigest())
    folder.joinpath('diagnostic.json' if expanded else 'technical.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(counts,per_doc,flush=True)


if __name__=='__main__':build(*map(Path,sys.argv[1:4]),expanded='--lines' in sys.argv[4:])
