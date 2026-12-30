"""Private S94 training notebook. Offline when all public weights are available."""
from pathlib import Path
import hashlib
import json
import random
import time
import torch
from transformers import get_linear_schedule_with_warmup

from research.meaning_ranking.train import fetch,MODEL,DIGEST
from research.meaning_transfer.model import Ranker,tokenizer,compare
from research.meaning_transfer.aligned import corpus

SEED=940051
N=131072
BATCH=64
HERE=Path(__file__).parent


@torch.inference_mode()
def evaluate(net,tok,rows):
    net.eval()
    total=[0,0]
    good=[0,0]
    for j in range(0,len(rows),BATCH):
        examples=rows[j:j+BATCH]
        z=compare(net,tok,examples,'cuda:0').tolist()
        for row,d in zip(examples,z):
            k=int(row[0][3]==row[1][3])
            total[k]+=1
            good[k]+=int(d>0)
    return dict(correct=good,n=total,rate=[a/b if b else None for a,b in zip(good,total)])


def run(assets,span):
    start=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    fetch(assets)
    train,val=corpus(assets/'train.parquet',span,N,SEED)
    net=Ranker(assets).to('cuda:0')
    tok=tokenizer(assets)
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=4e-5,weight_decay=.01)
    epochs=2
    scheduler=get_linear_schedule_with_warmup(optimizer,96,epochs*(len(train)//BATCH))
    scaler=torch.amp.GradScaler("cuda")
    init=evaluate(net,tok,val)
    print("ready",len(train),init,round(time.perf_counter()-start,2),flush=True)
    log=[]
    rng=random.Random(SEED+1)
    for epoch in range(epochs):
        net.train()
        rng.shuffle(train)
        losses=[]
        for j in range(0,len(train),BATCH):
            rows=train[j:j+BATCH]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                margin=compare(net,tok,rows,'cuda:0')
                loss=torch.nn.functional.softplus(-margin).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if (j//BATCH+1)%256==0:
                print(epoch,j+BATCH,round(sum(losses[-256:])/256,5),round(time.perf_counter()-start,1),flush=True)
        stats=evaluate(net,tok,val)
        print('epoch',epoch+1,stats,round(time.perf_counter()-start,1),flush=True)
        log.append(dict(epoch=epoch+1,metrics=stats,train_loss=sum(losses)/len(losses)))
        out=Path('transfer.safetensors')
        net.save(out)
        meta=dict(model=MODEL['revision'],base=DIGEST,seed=SEED,train=len(train),val=len(val),batch=BATCH,
                  lr=4e-5,initial=init,log=log,seconds=time.perf_counter()-start,
                  sha256=hashlib.sha256(out.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated(),torch=torch.__version__)
        Path('transfer_run.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':run(Path('/kaggle/temp/base'),HERE.parents[1]/'aligned.json')
