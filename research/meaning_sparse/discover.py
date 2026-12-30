"""Find a small set of relevant token identities from automatic transformations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import re
import pyarrow.parquet as pq

from research.meaning_studio.paragraphs import BAD,DIGEST
from wassermark.meaning_editor import grammar,language,sentences,Editor
from wassermark.meaning_subject import subject_edits
from wassermark.meaning_syntax import syntax_edits
from wassermark.meaning_text import words


def training(source,folder,parser):
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
    file=pq.ParquetFile(source)
    count=Counter()
    docs=[]
    k=0
    for b in file.iter_batches(1000,columns=['id','text']):
        if k>=59000:break
        if k>=49000:
            for r in b.to_pylist():
                s=r['text']
                count.update(words(s))
                if len(docs)>=150:continue
                pars=[]
                for x in s.splitlines():
                    x=x.strip()
                    if not x or BAD.search(x) or len(x.split())<10 or x[-1] not in '.!?»':continue
                    pars.append(x)
                    if sum(len(p.split()) for p in pars)>=225:break
                t='\n\n'.join(pars)
                if 140<=len(words(t))<=360:docs.append((r['id'],t))
        k+=len(b)
    print('training',len(docs),count.total(),flush=True)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'freq.json').write_text(json.dumps(count,ensure_ascii=False))
    result=[]
    checkpoints={}
    for j,(doc,text) in enumerate(docs):
        edits=list(subject_edits(text,model_dir=parser))
        for a,s in sentences(text):
            if language(s)!='ru': continue
            edits.extend(p.edit for p in grammar(s,a,parser,'ru'))
            if len(s)<460:
                for p in syntax_edits(s,'ru',model_dir=parser):
                    if p.cost<=2.4:
                        from wassermark.meaning_editor import local_edit
                        e=local_edit(s,p.text,a,p.kind,p.cost)
                        if e:edits.append(e)
        for e in edits:
            lhs=words(text[e.start:e.end])
            rhs=words(e.text)
            changed=set(lhs)^set(rhs)
            if not changed:continue
            result.append((doc,e.kind,sorted(changed)))
        if (j+1)%10==0 or j+1==len(docs):
            (folder/'diff.json').write_text(json.dumps(result,ensure_ascii=False))
            checkpoints[j+1]=len(result)
            (folder/'checkpoints.json').write_text(json.dumps(checkpoints)+'\n')
            print(j+1,len(result),flush=True)


if __name__=='__main__':training(*map(Path,sys.argv[1:]))
