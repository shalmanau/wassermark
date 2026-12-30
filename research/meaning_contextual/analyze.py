"""Parse generated patch tables. No lexical lookup or matching against a known collection."""
from collections import Counter
from dataclasses import asdict,replace
import json
from pathlib import Path
import re
import sys
from research.meaning_patch.evaluate import edits
from research.meaning_teacher.evaluate import send
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import SEED,estimate,words,apply
from .pack import tasks

HERE=Path(__file__).parent


def proposals(s,table,capped=False):
    lines=table.splitlines()
    if capped and not table.endswith(('\n','\r')):lines=lines[:-1]
    units=list(sentences(s))
    for line in lines:
        fields=line.strip('| \t').split('|')
        if len(fields)!=2:continue
        old,new=(v.strip() for v in fields)
        if not old or not new or s.count(old)!=1 or max(len(words(old)),len(words(new)))>8:continue
        for offset,segment in units:
            if old not in segment:continue
            for e,_ in edits(segment,offset,old+' => '+new,0):
                yield e


def analyze(w,gpu,work,output):
    expected={row['id']:row for row in tasks(w/'dev.json')}
    outputs={r['id']:r for r in map(json.loads,gpu.read_text().splitlines())}
    if set(expected)!=set(outputs):raise ValueError('incomplete')
    work.mkdir(parents=True,exist_ok=True)
    stats=[]
    for row in json.loads((w/'dev.json').read_text()):
        s=row['text']
        name=row['id']
        patches={}
        record={'id':name,'trials':{}}
        modes={}
        for i in [0,1]:
            for j in [0,1]:
                r=outputs[name+f'/{i}/{j}']
                modes[i,j]=list(dict.fromkeys(proposals(s,r['text'],r['capped'])))
        record['counts']={f'{a}/{b}':len(v) for (a,b),v in modes.items()}
        for mode,groups in [('zero',[(0,0),(1,0)]),('few',[(0,1),(1,1)]),
                              ('all',list(modes)),('shared',list(modes))]:
            counts=Counter(e for g in groups for e in modes[g])
            bank=[replace(e,cost=1.5-(.2*n)+.03*len(words(e.text))) for e,n in counts.items()
                  if mode!='shared' or n>=2]
            q=send(s,bank,'h',SEED)
            record['trials'][mode]=dict(n=len(bank),bound=round(estimate(s,bank),3),
                                       ok=q is not None,changes=len(q.edits) if q else 0)
            patches[mode]=dict(edits=[asdict(e) for e in bank],packet=asdict(q) if q else None)
        (work/(name+'.json')).write_text(json.dumps(patches,ensure_ascii=False))
        stats.append(record)
        print(name,record['counts'],[(m,r['bound'],r['ok']) for m,r in record['trials'].items()],flush=True)
    data=dict(capped=sum(int(r['capped']) for r in outputs.values()),n=len(outputs),docs=stats)
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':analyze(*map(Path,sys.argv[1:]))
