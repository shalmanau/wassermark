"""Estimate joint reachability at two beam widths. Never expose P2 to the writer."""
from pathlib import Path
import json
import subprocess
import time
from research.meaning_multiview.batched import run_batch,Paraphrase,ROOT,SPECS,ASSETS,enable_blas
from research.meaning_multiview.joint import project,constrained,render,src_id,phrases,sentences,words
from wassermark.meaning_text import Edit


def send(data,net,report):
    unique=dict.fromkeys(s for d in data for *_,opts in phrases(d,d['edits']) for s,_ in opts)
    maps={}
    for width in (1,3):
        values,stats=run_batch(net,list(unique),width,strict=True)
        maps[width]=dict(zip(unique,values,strict=True))
        report['prepare'][width]=dict(**stats,n=len(unique))
    started=time.monotonic()
    deliveries={}
    for d in data:
        row={'id':d['id'],'msg':d['msg'],'original':src_id(d['text']),'search':{},'files':{}}
        report['items'].append(row)
        deliveries[d['id']+'-base']=d['base']
        for setting,widths in [('one',[1]),('both',[1,3])]:
            views=[lambda x:x]+[maps[k].__getitem__ for k in widths]
            choices,bases=project(d,d['edits'],views)
            info,q=constrained(d,choices,bases,views,d['msg'])
            row['search'][setting]=info
            print('search',d['id'],setting,bool(q),info['bound'],flush=True)
            if q:
                key=d['id']+'-'+setting
                deliveries[key]=q.text
                info['expected']={str(k):src_id(render(q.text,maps[k].__getitem__)) for k in widths}
        for setting in ['base','one','both']:
            name=d['id']+'-'+setting
            if name in deliveries:
                row['files'][setting]={'R':{'sha':src_id(deliveries[name])}}
    report['search_seconds']=round(time.monotonic()-started,3)
    return deliveries


def replay(deliveries,net,report,root):
    lines=[]
    spans={}
    for key,text in deliveries.items():
        (root/(key+'-R.txt')).write_text(text)
        parts=[s for _,s in sentences(text)]
        spans[key]=slice(len(lines),len(lines)+len(parts))
        lines.extend(parts)
    def save():
        (root/'beam.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    save()
    for k in (1,3,2):
        output,stats=run_batch(net,lines,k,strict=True)
        report['replay'][k]=dict(**stats,n=len(lines))
        for row in report['items']:
            for setting,record in row['files'].items():
                name=row['id']+'-'+setting
                a=spans[name]
                final=' '.join(output[a])
                (root/(name+'-P'+str(k)+'.txt')).write_text(final)
                record['P'+str(k)]=dict(sha=src_id(final),n=len(output[a]),
                    changed=sum(words(s)!=words(t) for s,t in zip(lines[a],output[a],strict=True)))
        save()


def main():
    enable_blas()
    from research.meaning_gate.run import fetch
    data=json.loads((ROOT/'input.json').read_text())
    for d in data:d['edits']=[Edit(**e) for e in d['edits']]
    folder=ASSETS/'ru-t5'
    fetch(SPECS,folder)
    subprocess.run(['ct2-transformers-converter','--model',str(folder),'--output_dir',
                    str(ASSETS/'rut5-full'),'--quantization','float32'],check=True)
    net=Paraphrase(ASSETS/'rut5-full',folder/'spiece.model',dtype='float32')
    report=dict(prepare={},items=[],replay={})
    ready=send(data,net,report)
    replay(ready,net,report,Path('.'))


if __name__=='__main__':main()
