"""Replication of the fixed S126 conditions on an INT8 CPU pool, with fresh workers per pass."""
from pathlib import Path
import json
import multiprocessing
import os
import subprocess
import time

from research.meaning_multiview.kaggle_t5 import (
    ROOT,HERE,SPECS,ASSETS,Paraphrase,Edit,words,phrases,src_id,select_article,
    render,readings,sentences,asdict,Counter,
)
WORKER=None


def load():
    global WORKER
    WORKER=Paraphrase(ASSETS/'rut5-ct2',ASSETS/'ru-t5'/'spiece.model',device='cpu',dtype='int8')


def execute(task):
    s,width=task
    WORKER.fallbacks.clear()
    result=WORKER.generate(s,width)
    return result,dict(WORKER.fallbacks)


def run(strings,width,workers,name):
    t=time.monotonic()
    out=[]
    counts=Counter()
    temp=Path(name+'.jsonl')
    with multiprocessing.get_context('spawn').Pool(workers,initializer=load) as pool, temp.open('w') as stream:
        calls=pool.imap(execute,((s,width) for s in strings),chunksize=2)
        for i,(response,count) in enumerate(calls):
            counts.update(count)
            out.append(response)
            print(json.dumps([src_id(strings[i]),response],ensure_ascii=False),file=stream)
            if (i+1)%100==0 or i+1==len(strings):
                stream.flush()
                print('jobs',name,i+1,round(time.monotonic()-t,2),flush=True)
    return out,dict(seconds=round(time.monotonic()-t,2),fallbacks=dict(counts))


def main():
    import ctranslate2
    from research.meaning_gate.run import fetch
    t=time.monotonic()
    data=json.loads((ROOT/'input.json').read_text())
    doc=data['doc']
    reference=json.loads((HERE/'index.json').read_text())[2]
    if doc['id']!=reference['id'] or src_id(doc['text'])!=reference['sha256']:
        raise ValueError('not the public development article')
    folder=ASSETS/'ru-t5'
    fetch(SPECS,folder)
    subprocess.run(['ct2-transformers-converter','--model',str(folder),'--output_dir',
                    str(ASSETS/'rut5-ct2'),'--quantization','int8'],check=True)
    raw=[Edit(**e) for e in data['inputs']]
    unique={src_id(s):s for _,_,_,opts in phrases(doc,raw) for s,_ in opts}
    workers=min(4,len(os.sched_getaffinity(0)))
    info=dict(model=SPECS['repo'],device='cpu',workers=workers,compute='int8',
              runtime=ctranslate2.__version__,loaded=round(time.monotonic()-t,2))
    print('ready',len(unique),info,flush=True)
    texts,metrics=run(list(unique.values()),1,workers,'paraphrases')
    cache=dict(zip(unique,texts,strict=True))
    info.update(sender=metrics['seconds'],fallbacks=metrics['fallbacks'],count=len(unique))
    started=time.monotonic()
    runs,nominee,views=select_article(data,cache)
    info.update(search_seconds=round(time.monotonic()-started,2),runs=runs)
    def save():
        info['elapsed']=round(time.monotonic()-t,2)
        Path('multi.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    save()
    if not nominee:return
    channels,kind,mail,packet=nominee
    Path('packet.json').write_text(json.dumps(asdict(packet),ensure_ascii=False))
    print('selected',channels,kind,mail,len(packet.edits),flush=True)
    info.update(channels=channels,mode=kind,message=mail,edits=len(packet.edits),checks={})
    for name in ('R','E','T'):
        text=packet.text if name=='R' else render(packet.text,views[name])
        Path(name+'.txt').write_text(text)
        info['checks'][name]=readings(text,mail)
    save()
    original=[s for _,s in sentences(packet.text)]
    for width in (1,3):
        if width==3 and time.monotonic()-t+2.3*info['checks']['P1']['seconds']>4280:
            print('not enough time for an external width',flush=True)
            return
        name='P'+str(width)
        lines,stats=run(original,width,workers,name)
        text=' '.join(lines)
        Path(name+'.txt').write_text(text)
        info['checks'][name]=dict(**readings(text,mail),**stats,
           phrases=len(lines),different=sum(words(a)!=words(b) for a,b in zip(original,lines,strict=True)),
           mismatch=sum(views['P'](a)!=b for a,b in zip(original,lines,strict=True)))
        print('checked',name,info['checks'][name],flush=True)
        save()


if __name__=='__main__':main()
