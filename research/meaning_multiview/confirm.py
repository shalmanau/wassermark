"""Fresh Kaggle translation of *assembled* public articles, without the bank or reader."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from scripts.pack_kernel import build
from wassermark.meaning_editor import sentences
from .joint import cached,src_id
from .replay import readings

HERE=Path(__file__).parent


def cases(w):
    for name,row in json.loads((HERE/'a_pair.json').read_text()).items():
        r=row['AA'][0]
        if not r['success']:continue
        txt=(w/'joint_packets'/f'{name}-AA-h.txt').read_text()
        if src_id(txt)!=r['sha']:raise ValueError('input changed')
        yield name, 'AA', 'h', txt, name!='wiki-4830296'
    for name,row in json.loads((HERE/'pair.json').read_text()).items():
        r=row['2'][-1]
        if not r['success']:continue
        txt=(w/'joint_packets'/f"{name}-2-{r['payload']}.txt").read_text()
        if src_id(txt)!=r['sha']:raise ValueError('input changed')
        yield name,'BB',r['payload'],txt,False


def pack(w,dest,user):
    path=dest.parent/'m123-mt.jsonl'
    with path.open('w') as f:
        for i,(_,_,_,text,both) in enumerate(cases(w)):
            for j,(_,p) in enumerate(sentences(text)):
                print(json.dumps([f'{i}.{j}',int(both),p],ensure_ascii=False),file=f)
    build(dest,user,'wassermark-view-replay','research/meaning_multiview/kaggle_mt.py',[
        'research/meaning_multiview/translator.json','research/meaning_gate/run.py',
        'research/meaning_gate/models.json','research/meaning_large/pilot.py','research/meaning_large/model.json',
        'research/meaning_multiview/translate.py'],[],
        data={'tasks.jsonl':path},deps=['ctranslate2==4.9.5','sentencepiece>=0.2',
        'sacremoses==0.1.1','transformers==4.57.6'],cpu=True)


def check(w,path):
    outputs={}
    for idx,beam,digest,result in map(json.loads,(path/'views.jsonl').read_text().splitlines()):
        if (idx,beam) in outputs:raise ValueError('duplicate')
        outputs[idx,beam]=digest,result
    result=[]
    for i,(name,mode,message,txt,both) in enumerate(cases(w)):
        item=dict(id=name,mode=mode,local_selection=not both,source=readings(txt,message),payload=message)
        for width in ((1,3) if both else (1,)):
            view=cached(w,str(width),dict(id=name))
            lines=[]
            ref=[]
            for j,(_,p) in enumerate(sentences(txt)):
                digest,t=outputs.pop((f'{i}.{j}',width))
                if digest!=src_id(p):raise ValueError('changed source')
                lines.append(t)
                ref.append(view(p))
            record=dict(phrases=len(lines),different=sum(a!=b for a,b in zip(lines,ref,strict=True)),
                        failed=lines.count(None))
            if None not in lines:
                out=' '.join(lines)
                record.update(readings(out,message))
                (w/'cold').mkdir(exist_ok=True)
                (w/'cold'/f'{name}-{mode}-k{width}.txt').write_text(out)
            item[str(width)]=record
        result.append(item)
        print(name,mode,[(v['different'],v.get('exact'),v.get('single')) for k,v in item.items() if k.isdecimal()])
    if outputs:raise ValueError('excess data')
    summary=dict(timing=json.loads((path/'timing.json').read_text())['seconds'],results=result)
    (HERE/'confirm.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    args=list(map(Path,sys.argv[2:4]))
    if sys.argv[1]=='pack':pack(*args,sys.argv[4])
    elif sys.argv[1]=='check':check(*args)
    else:raise SystemExit('expected pack or check')
