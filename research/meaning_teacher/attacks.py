"""Public teacher experiment, fresh views via the same sentence boundary rule."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

from research.meaning_multiview.joint import project,constrained,render,assessment
from research.meaning_multiview.prepare import read_cache,phrases,src_id,Translator
from research.meaning_multiview.translate import render as translate
from research.meaning_multiview.kaggle_t5 import Paraphrase
from research.meaning_multiview.replay import readings
from .evaluate import docs,variants,HERE
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import SEED,words


def new_channel(w,mode):
    if mode=='paraphrase':
        net=Paraphrase(w/'rut5-ct2',w/'runtime'/'spiece.model',device='cpu',dtype='int8')
        return lambda s:net.generate(s,1)
    net=Translator(w,width=3 if mode=='beam3' else 1)
    return lambda s:translate(net,s)


def transformed(w,text,mail,mode,out):
    fn=new_channel(w,mode)
    t=time.monotonic()
    pairs=[(s,fn(s)) for _,s in sentences(text)]
    x=' '.join(s for _,s in pairs)
    out.write_text(x)
    return dict(**readings(x,mail),elapsed=round(time.monotonic()-t,3),
                phrases=len(pairs),changed=sum(words(a)!=words(b) for a,b in pairs))


def run(w,mode,lo=0,hi=12):
    root=w/'teacher-attacks'
    root.mkdir(exist_ok=True)
    stats=[]
    for doc in list(docs(w))[int(lo):int(hi)]:
        name=doc['id']
        source=w/'teacher-packets'/(name+'-h.json')
        if not source.exists():continue
        output=root/(name+'-'+mode+'.json')
        if output.exists():
            stats.append(json.loads(output.read_text()))
            continue
        direct=json.loads(source.read_text())['text']
        report=dict(id=name,sha256=src_id(direct))
        if mode!='joint':
            report['direct']=transformed(w,direct,'h',mode,output.with_suffix('.txt'))
        else:
            _,edits=variants(w,name,doc['text'])
            path=root/(name+'-words.jsonl')
            values=read_cache(path)
            fn=new_channel(w,'translate')
            start=time.monotonic()
            with path.open('a') as f:
                for i,_,s,options in phrases(doc,edits):
                    for text,_ in options:
                        key=src_id(text)
                        if key in values:continue
                        values[key]=fn(text)
                        print(json.dumps([key,values[key]],ensure_ascii=False),file=f,flush=True)
                    if i%5==4:print('prepared',name,i+1,len(values),round(time.monotonic()-start,1),flush=True)
            views=[lambda s:s,lambda s:values[src_id(s)]]
            mv,bs=project(doc,edits,views)
            info,q=constrained(doc,mv,bs,views,'h')
            report.update(search=info,success=bool(q),sentences=len(values),
                          elapsed=round(time.monotonic()-start,3))
            if q:
                output.with_suffix('.txt').write_text(q.text)
                reference=render(q.text,views[1])
                report['ru']=readings(q.text,'h')
                for target in ('translate','beam3'):
                    out=root/(name+'-joint-'+target+'.txt')
                    report[target]=transformed(w,q.text,'h',target,out)
                    report[target]['same_as_precomputed']=src_id(reference)==report[target]['sha256']
        print('completed',name,mode,report.get('success'),flush=True)
        stats.append(report)
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return stats


if __name__=='__main__':
    mode=sys.argv[2]
    stats=run(Path(sys.argv[1]),*sys.argv[2:])
    if len(sys.argv)==3:
        (HERE/(mode+'.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
