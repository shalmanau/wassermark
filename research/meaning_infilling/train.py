"""Train an open vocabulary span transducer. All evaluation articles are absent."""
from pathlib import Path
import math
import hashlib
import json
import random
import time
import shutil
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM,get_linear_schedule_with_warmup

import research.meaning_ranking.train as source
from research.meaning_infilling.spans import corpus,Pieces

SEED=980033
N=147456
BATCH=96
HERE=Path(__file__).parent
SPEC=json.loads((HERE/'model.json').read_bytes())

def tensors(rows):
    x=np.zeros((len(rows),max(len(z[0]) for z in rows)),dtype=np.int64)
    y=np.full((len(rows),max(len(z[1]) for z in rows)),-100,dtype=np.int64)
    for i,(a,b,_) in enumerate(rows):
        x[i,:len(a)]=a
        y[i,:len(b)]=b
    return (torch.from_numpy(a).to('cuda') for a in (x,y))


def step(net,rows):
    x,y=tensors(rows)
    out=net(input_ids=x,attention_mask=(x!=0).long(),labels=y,use_cache=False)
    return out.loss,out.logits,y


@torch.inference_mode()
def evaluate(net,rows):
    net.eval()
    good=[0,0]
    total=[0,0]
    losses=[]
    for i in range(0,len(rows),BATCH):
        examples=rows[i:i+BATCH]
        loss,logits,y=step(net,examples)
        losses.append(float(loss))
        correct=((logits.argmax(-1)==y)|(y==-100)).all(1).tolist()
        for row,d in zip(examples,correct):
            k=int(row[2])
            total[k]+=1
            good[k]+=int(d)
    return dict(loss=sum(losses)/len(losses),teacher_forced_exact=good,n=total,rate=[a/b if b else None for a,b in zip(good,total)])


def run(assets):
    start=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    source.MODEL=SPEC
    source.fetch(assets)
    sp=Pieces(assets/'spiece.model')
    train,val=corpus(assets/'train.parquet',sp,N,SEED)
    net=AutoModelForSeq2SeqLM.from_pretrained(assets,local_files_only=True,use_safetensors=True,
                     trust_remote_code=False,attn_implementation='eager').float().to('cuda')
    lr=1.5e-4
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,fused=True)
    epochs=2
    scheduler=get_linear_schedule_with_warmup(optimizer,96,epochs*(len(train)//BATCH))
    scaler=torch.amp.GradScaler("cuda",init_scale=512.)
    init=evaluate(net,val[:480])
    print("ready",len(train),init,round(time.perf_counter()-start,2),flush=True)
    log=[]
    rng=random.Random(SEED+1)
    fp16=True
    for epoch in range(epochs):
        net.train()
        rng.shuffle(train)
        for k in range(0,N,BATCH*24):
            train[k:k+BATCH*24]=sorted(train[k:k+BATCH*24],key=lambda r:len(r[0]))
        losses=[]
        for j in range(0,len(train),BATCH):
            rows=train[j:j+BATCH]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=fp16):
                loss,_,y=step(net,rows)
            if not torch.isfinite(loss):
                if not fp16:raise ValueError("nonfinite FP32")
                print("switch FP32",epoch,j,flush=True)
                fp16=False
                loss,_,y=step(net,rows)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if (j//BATCH+1)%96==0 or j==0:
                dt=round(time.perf_counter()-start,1)
                print(epoch,j+BATCH,round(float(np.mean(losses[-96:])),4),dt,scaler.get_scale(),flush=True)
                if dt>1290:break
        stats=evaluate(net,val)
        print('epoch',epoch+1,stats,round(time.perf_counter()-start,1),flush=True)
        log.append(dict(epoch=epoch+1,metrics=stats,train_loss=sum(losses)/len(losses),steps=len(losses)))
        out=Path('span')
        net.save_pretrained(out,safe_serialization=True)
        for name in ('spiece.model','tokenizer_config.json','special_tokens_map.json'):
            shutil.copyfile(assets/name,out/name)
        meta=dict(model=SPEC['revision'],base=source.DIGEST,seed=SEED,train=len(train),val=len(val),batch=BATCH,
                  lr=lr,fp16=fp16,initial=init,log=log,seconds=time.perf_counter()-start,
                  sha256=hashlib.sha256((out/'model.safetensors').read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated(),torch=torch.__version__)
        Path('span_run.json').write_text(json.dumps(meta,indent=2)+'\n')
        if meta['seconds']>1150:break

if __name__=='__main__':run(Path('/kaggle/temp/base'))
