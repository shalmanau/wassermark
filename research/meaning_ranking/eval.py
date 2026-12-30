"""Reproduce the fixed S90 manual comparison, with no articles used for training."""
import json
from time import perf_counter
from pathlib import Path
import re
from hashlib import sha256
import sys
import numpy as np
from scipy.stats import rankdata

from .net import Ranker,logits,tokenizer,torch

def focus(s,t,head):
    a,b=list(re.finditer(r"\w+",s)),list(re.finditer(r"\w+",t))
    if not a or not b:return (s,t,0,len(s),0,len(t),head)
    k,j=0,0
    while k+1<min(len(a),len(b)) and a[k].group().lower()==b[k].group().lower():
        k+=1
    while k+j+1<min(len(a),len(b)) and a[-1-j].group().lower()==b[-1-j].group().lower():
        j+=1
    return (s,t,a[k].start(),a[-1-j].end(),b[k].start(),b[-1-j].end(),head)


def auc(y,v):
    y=np.asarray(y,dtype=bool)
    n=y.sum()
    return float((rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


@torch.inference_mode()
def score(net, tok, pairs, batch=24):
    ordered=sorted(enumerate(pairs),key=lambda p:len(p[1][0]))
    out=[None]*len(pairs)
    for i in range(0,len(pairs),batch):
        jobs=ordered[i:i+batch]
        vals=logits(net,tok,[p[1] for p in jobs],'cpu').tolist()
        for (ix,_),value in zip(jobs,vals):
            out[ix]=-value
    return out


def evaluate(base,work):
    torch.set_num_threads(1)
    net=Ranker(base)
    net.restore(work/'rank/rank.safetensors')
    net.eval()
    tok=tokenizer(base)
    s=work/'syntax'
    docs=json.loads((s/'s90_dev.json').read_bytes())
    labels=json.loads(Path('research/meaning_permute/first_grades.json').read_bytes())
    p=json.loads((s/'s90_dev_scores.json').read_bytes())
    t=json.loads((s/'first_t5.json').read_bytes())
    start=perf_counter()
    scoremap=dict(zip([r['id'] for r in docs],
                      score(net,tok,[focus(r['from'],r['to'],0) for r in docs])))
    (work/'dev_rank.json').write_text(json.dumps(scoremap))
    print("order",len(docs),round(perf_counter()-start,2),flush=True)
    stats={}
    ids=[r['id'] for r in labels]
    for name,y in [('meaning',[r['meaning'] for r in labels]),('natural',[r['natural'] for r in labels]),
                   ('overall',[r['meaning'] and r['natural'] and r['grammar'] for r in labels])]:
        marks={
            'RuCoLA': [p[i][1]-p[i][0] for i in ids],
            'T5': [t[i][1]-t[i][0] for i in ids],
            'learned': [scoremap[i] for i in ids],
        }
        stats[name]={k:round(auc(y,v),6) for k,v in marks.items()}
        print(name,sum(y),len(y),stats[name],flush=True)
    out={"n":len(ids),"auc":stats,"sha256":sha256((work/'rank/rank.safetensors').read_bytes()).hexdigest(),
         "dev":[{'id':i,'score':round(scoremap[i],6)} for i in ids]}
    Path('research/meaning_ranking/dev.json').write_text(json.dumps(out,indent=2)+'\n')
    jobs=list(map(json.loads,(work/'judge.jsonl').read_text().splitlines()))
    start=perf_counter()
    scores=score(net,tok,[focus(r['s'],r['t'],int(r['kind'] not in ('q0','q1'))) for r in jobs])
    (work/'judge_rank.json').write_text(json.dumps(scores))
    print("lexical",len(scores),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':evaluate(*map(Path,sys.argv[1:]))
