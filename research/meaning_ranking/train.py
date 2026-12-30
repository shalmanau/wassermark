"""Private training job. No user text or evaluation documents are inputs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
from pathlib import Path
import time
import sys
import requests
import pyarrow.parquet as pq
import torch
from transformers import get_linear_schedule_with_warmup

from research.meaning_ranking.net import Ranker,tokenizer,logits
from research.meaning_ranking.noise import dictionary,corrupt

HERE=Path(__file__).parent
MODEL=json.loads((HERE/'model.json').read_bytes())
NMT='https://huggingface.co/datasets/fyaronskiy/ru-paraphrase-NMT-Leipzig-cleaned/resolve/c3556fbb55ea7b9d27aa56cec2c985d3481bd0ff/data/train-00000-of-00001.parquet'
DIGEST='d2f59c343b79ab073b280352ddc3acbd644555bd36215e1928bca15c31ab192d'
SEED=930071
N=98304
HOLD=2048
BATCH=64


def fetch(assets):
    assets.mkdir(exist_ok=True,parents=True)
    jobs=[(NMT,'train.parquet',DIGEST)]
    jobs += [(f"https://huggingface.co/{MODEL['repo']}/resolve/{MODEL['revision']}/{n}",n,d)
              for n,d in MODEL['files'].items()]
    def get(job):
        url,n,d = job
        path = assets/n
        if path.exists():
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==d:return
        for attempt in range(3):
            try:
                with requests.get(url+['','?download=true','?raw=true'][attempt],stream=True,timeout=(15,60)) as resp:
                    if not resp.ok:raise ValueError(resp.status_code)
                    h=hashlib.sha256()
                    with path.open('wb') as stream:
                        for part in resp.iter_content(2**20):
                            h.update(part)
                            stream.write(part)
                    if h.hexdigest()!=d:raise ValueError('digest')
                    print(n,'checked',flush=True)
                    return
            except (requests.RequestException,ValueError) as e:
                print(n,type(e).__name__,attempt,flush=True)
        raise RuntimeError('missing '+n)
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,jobs))


def data(file,span):
    vocab = dictionary(json.loads(span.read_bytes()))
    rng=random.Random(SEED)
    values=[]
    seen=set()
    for block in pq.ParquetFile(file).iter_batches(30000,columns=['original']):
        for s in block.column(0).to_pylist():
            if s in seen:continue
            val=corrupt(s,vocab,len(values)%2,rng)
            if val:
                seen.add(s)
                values.append(val)
            if len(values)==N+HOLD:break
        if len(values)==N+HOLD:break
    assert len(values)==N+HOLD
    rng.shuffle(values)
    return values[HOLD:],values[:HOLD]


@torch.inference_mode()
def evaluate(net,tok,rows):
    net.eval()
    total=[0,0]
    good=[0,0]
    for j in range(0,len(rows),BATCH):
        examples=rows[j:j+BATCH]
        z=logits(net,tok,examples,'cuda:0').tolist()
        for row,d in zip(examples,z):
            k=row[-1]
            total[k]+=1
            good[k]+=int(d>0)
    return dict(correct=good,n=total,rate=[a/b for a,b in zip(good,total)])


def run(assets,span):
    t=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    fetch(assets)
    start=time.perf_counter()
    train,val=data(assets/'train.parquet',span)
    net=Ranker(assets).to('cuda:0')
    tok=tokenizer(assets)
    lr=4e-5
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
    epochs=2
    scheduler=get_linear_schedule_with_warmup(optimizer,96,epochs*(N//BATCH))
    scaler=torch.amp.GradScaler("cuda")
    init=evaluate(net,tok,val)
    print("ready",len(train),init,round(time.perf_counter()-t,2),flush=True)
    log=[]
    rng=random.Random(SEED+1)
    for epoch in range(epochs):
        net.train()
        rng.shuffle(train)
        # Bucket only within randomized blocks, to avoid a curriculum by length.
        for begin in range(0,N,BATCH*20):
            train[begin:begin+BATCH*20]=sorted(train[begin:begin+BATCH*20],key=lambda r:len(r[0]))
        losses=[]
        for j in range(0,N,BATCH):
            rows=train[j:j+BATCH]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                margin=logits(net,tok,rows,'cuda:0')
                loss=torch.nn.functional.softplus(-margin).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if (j//BATCH+1)%192==0:
                print(epoch,j+BATCH,round(sum(losses[-192:])/192,5),round(time.perf_counter()-t,1),flush=True)
        stats=evaluate(net,tok,val)
        print('epoch',epoch+1,stats,round(time.perf_counter()-t,1),flush=True)
        log.append(dict(epoch=epoch+1,metrics=stats,train_loss=sum(losses)/len(losses)))
        out=Path('rank.safetensors')
        net.save(out)
        meta=dict(model=MODEL['revision'],base=DIGEST,seed=SEED,train=N,val=HOLD,batch=BATCH,
                  lr=lr,initial=init,log=log,seconds=time.perf_counter()-t,fetch_s=start-t,
                  sha256=hashlib.sha256(out.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated(),torch=torch.__version__)
        Path('rank_run.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':run(Path('/kaggle/temp/base'),HERE.parents[1]/'aligned.json')
