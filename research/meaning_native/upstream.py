"""Known-length four-byte comparison with unmodified MaskedStego, S106-U adapter."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

from research.meaning_baseline106.runner import MODEL_SHA, verify, upstream, read, write
from wassermark.meaning_text import words


def once(sender,receiver,s,msg):
    payload=''.join(format(x,'08b') for x in msg)
    t0=time.monotonic()
    out,raw,row=write(sender,s,payload)
    t1=time.monotonic()
    result=read(receiver,out,len(payload))
    t2=time.monotonic()
    alt=read(receiver,raw,len(payload)) if raw!=out else result
    changes=Counter(words(s))-Counter(words(out))
    data=dict(sent=row['written'],status=row['status'],decoded=len(result['bits']),
              clean=row['status']=='ok' and result['bits']==payload,
              unformatted=row['status']=='ok' and alt['bits']==payload,
              numbers_same=re.findall(r'\d+',s)==re.findall(r'\d+',out),
              removed=sum(changes.values()),words_prefix=row['words'],
              writing=t1-t0,reading=t2-t1)
    return data,out


def main():
    parser=argparse.ArgumentParser()
    for name in ('checkout','bert','source','dest'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--n',type=int,default=200)
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    for model,digest in MODEL_SHA.items():
        verify(args.bert/model,digest)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ctor=upstream(args.checkout)
    sender,receiver=ctor(str(args.bert)),ctor(str(args.bert))
    rows=[]
    for i,d in enumerate(map(json.loads,args.source.read_text().splitlines())):
        if i>=args.n:
            break
        msg=random.Random(154000+int(d['id'])).randbytes(4)
        metrics,t=once(sender,receiver,d['text'],msg)
        metrics['id']=d['id']
        rows.append(metrics)
        (args.dest/(d['id']+'.txt')).write_text(t)
        (args.dest/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(i,d['id'],metrics['clean'],metrics['numbers_same'],metrics['removed'],
              round(metrics['writing']+metrics['reading'],2),flush=True)


if __name__=='__main__':
    main()
