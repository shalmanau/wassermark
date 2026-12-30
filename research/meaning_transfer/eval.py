"""Measure both directions of S87 lexical edits with fixed context."""
import json
from pathlib import Path
import sys
import time
from research.meaning_transfer.model import Ranker,tokenizer,torch,batch
from research.meaning_transfer.aligned import context


@torch.inference_mode()
def run(base,work):
    torch.set_num_threads(1)
    net=Ranker(base)
    net.restore(work/'transfer/transfer.safetensors')
    net.eval()
    tok=tokenizer(base)
    candidates=json.loads((work/'lexical.json').read_bytes())
    rows=list(map(json.loads,(work/'judge.jsonl').read_text().splitlines()))
    ids={(r['s'],r['t']):i for i,r in enumerate(rows)}
    inputs={}
    for r in candidates:
        s,a,b,y=r['s'],r['start'],r['end'],r['b']
        t=s[:a]+y+s[b:]
        if (s,t) in ids:
            inputs[ids[s,t]]=[context(s,a,b,y),context(t,a,a+len(y),s[a:b])]
    score={}
    order=sorted(inputs,key=lambda i:len(rows[i]['s']))
    start=time.perf_counter()
    for j in range(0,len(order),24):
        keys=order[j:j+24]
        x=[v for i in keys for v in inputs[i]]
        z=net(*batch(tok,x,'cpu')).view(-1,2).tolist()
        score.update(zip(keys,z))
    print(len(score),round(time.perf_counter()-start,2))
    (work/'judge_transfer.json').write_text(json.dumps(score)+'\n')

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
