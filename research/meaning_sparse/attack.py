"""Fresh blind calls after perturbing the visible result of each actual attempt."""
from __future__ import annotations
from pathlib import Path
import json
from hashlib import sha256
import sys
import random
from collections import Counter

from research.meaning_studio.negatives import KEYS
from wassermark.meaning_sparse import read_all,write_sparse,ANCHORS
from wassermark.meaning_text import WORD_RE,Edit,words,encode
from wassermark.meaning_short import write_short


def attack(result,key,message,seed,random_n=12):
    ms=list(WORD_RE.finditer(result))
    tokens=words(result)
    rng=random.Random(seed)
    anchors=[i for i,w in enumerate(tokens) if w in ANCHORS]
    kinds={}
    for mode in ('random','anchor'):
        indices=range(len(ms)) if mode=='random' else anchors
        out=Counter()
        for i in rng.sample(list(indices),min(len(indices),random_n if mode=='random' else 4)):
            j=rng.randrange(len(ms))
            for _ in range(500):
                if tokens[i]!=tokens[j] and tokens[j] not in ANCHORS:break
                j=rng.randrange(len(ms))
            if mode=='random':
                j=rng.randrange(len(ms))
                while tokens[i]==tokens[j]:j=rng.randrange(len(ms))
            doc=result[:ms[i].start()]+ms[j].group()+result[ms[i].end():]
            seen=read_all(doc,key=key)
            out['n']+=1
            if seen:
                out['ok' if seen.message==message else 'other']+=1
                if seen.message!=message and not seen.tentative:out['wrong_strong']+=1
        kinds[mode]=dict(out)
    return kinds


def evaluate(file,folder,out):
    r=json.loads(file.read_text())
    text=r['text']
    edits=[Edit(**q) for q in r.get('combined',r['edits'])]
    docs=[]
    for j,key in enumerate(KEYS):
        for msg in ('h','я'):
            seed=47004+j+(msg=='я')*4
            main=encode(text,msg,edits,key=key)
            if main and not main.edits:main=None
            sparse=write_sparse(text,msg,edits,key=key)
            optimized=main if main and main.protected else sparse or main
            short=write_short(text,msg,edits,key=key)
            ds=write_sparse(text,msg,edits,key=key,short=True)
            data={}
            seen={}
            for name,obj in [('strong',main),('sparse',sparse),('sparse_short',ds),('any',main or short),
                  ('priority',optimized or ds or short),('resilient',main if main and main.protected else sparse or ds or main or short)]:
                if not obj:
                    data[name]=None
                    continue
                got=read_all(obj.text,key=key)
                if not got or got.message!=msg:
                    data[name]=None
                    continue
                if obj.text not in seen:
                    seen[obj.text]=dict(sha=sha256(obj.text.encode()).hexdigest(),profile=got.method,
                          n=len(obj.edits),**attack(obj.text,key,msg,seed))
                data[name]=seen[obj.text]
            docs.append(dict(key=j,msg=msg,results=data))
    out.append(dict(id=file.stem,source=folder,records=docs))
    print(folder,file.stem,sum(bool(r['results']['resilient']) for r in docs),flush=True)


def run(w,output):
    out=[]
    for group,folder in [('fast',w/'fast'),('combined',w/'channel/subject/primary_p5/edits')]:
        for file in sorted(folder.glob('*.json')):
            evaluate(file,group,out)
            output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
