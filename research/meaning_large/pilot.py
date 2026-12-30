"""Candidate discovery and directional scoring on the same six public dev texts."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

import requests
import torch
from transformers import AutoModelForSeq2SeqLM,AutoTokenizer

HERE=Path(__file__).parent
SPEC=json.loads((HERE/'model.json').read_bytes())
SEED=1020043
BEAMS=12
TIMEOUT=1420


def bounded(url,path,digest,size=2950734544):
    """Retry failed ranges independently, abort unless the full hash matches."""
    import os
    step=32*1024*1024
    with path.open('w+b') as data:
        data.truncate(size)
        def chunk(lo):
            hi=min(size,lo+step)-1
            for attempt in range(5):
                try:
                    headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'}
                    opts={'download':'true','part':lo,'attempt':attempt}
                    with requests.get(url,params=opts,headers=headers,timeout=(15,50),stream=True) as resp:
                        if resp.status_code!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{size}':
                            raise ValueError('bad range')
                        cursor=lo
                        for z in resp.iter_content(2**20):
                            if cursor+len(z)>hi+1 or os.pwrite(data.fileno(),z,cursor)!=len(z):
                                raise ValueError('bad write')
                            cursor+=len(z)
                        if cursor!=hi+1:raise ValueError('incomplete range')
                    return
                except (ValueError,requests.RequestException) as e:
                    print('range',lo,type(e).__name__,'attempt',attempt+1,flush=True)
                    time.sleep(2**attempt)
            raise RuntimeError('range failed')
        with ThreadPoolExecutor(5) as pool:
            for i,_ in enumerate(pool.map(chunk,range(0,size,step)),1):
                if i%10==0:print('checked',i,'chunks',flush=True)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('wrong model')
    print(path.name,'checked',flush=True)


def fetch(assets):
    assets.mkdir(parents=True,exist_ok=True)
    def get(job):
        n,d=job
        path=assets/n
        if path.exists():
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==d:return
        url=f"https://huggingface.co/{SPEC['repo']}/resolve/{SPEC['revision']}/{n}"
        if n=='model.safetensors':
            return bounded(url,path,d)
        for attempt in range(3):
            try:
                with requests.get(url+['','?download=true','?raw=true'][attempt],stream=True,timeout=(15,75)) as resp:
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
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,SPEC['files'].items()))


@torch.inference_mode()
def run():
    start=time.monotonic()
    def elapsed():return round(time.monotonic()-start,3)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(2)
    folder=Path('/kaggle/temp/base')
    fetch(folder)
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    net=AutoModelForSeq2SeqLM.from_pretrained(folder,local_files_only=True,use_safetensors=True,
             trust_remote_code=False,attn_implementation='eager',dtype=torch.float32).cuda().eval()
    jobs=json.loads((HERE.parents[1]/'jobs.json').read_bytes())
    print('ready',len(jobs),elapsed(),flush=True)
    pairs={}
    for _,a,b in jobs:
        pairs[a,b]=pairs[b,a]=pairs[a,a]=None
    seq=list(pairs)
    seq.sort(key=lambda t:max(map(len,t)))
    def encode(texts):
        return tokenizer(texts,return_tensors='pt',padding=True,truncation=False).to('cuda')
    with Path('scores.jsonl').open('w') as stream:
        for i in range(0,len(seq),16):
            if elapsed()>TIMEOUT:break
            block=seq[i:i+16]
            x,y=(encode(list(group)) for group in zip(*block))
            labels=y.input_ids.masked_fill(~y.attention_mask.bool(),-100)
            out=net(**x,labels=labels,use_cache=False)
            loss=torch.nn.functional.cross_entropy(out.logits.transpose(1,2),labels,reduction='none').sum(dim=1)
            if not torch.isfinite(loss).all():raise ValueError('nonfinite loss')
            for (s,t),v in zip(block,loss.tolist(),strict=True):
                pairs[s,t]=-v
            if (i//16)%64==0:print('rank',i,elapsed(),flush=True)
        for ix,s,t in jobs:
            print(json.dumps([ix,pairs[s,s],pairs[s,t],pairs[t,s]]),file=stream)
    done=elapsed()
    rows=sorted([(j,s) for j,s,t in jobs if j.startswith('j/') and s==t],key=lambda t:len(t[1]))
    count=[0,0]
    with Path('beams.jsonl').open('w') as stream:
        for mode in (0,1):
            for i in range(0,len(rows),4):
                if elapsed()>TIMEOUT:break
                batch=rows[i:i+4]
                x=encode([s for j,s in batch])
                y=net.generate(**x,num_beams=BEAMS,num_return_sequences=BEAMS,
                    max_new_tokens=min(172,int(1.5*x.input_ids.shape[1])+6),early_stopping=True,
                    encoder_no_repeat_ngram_size=3 if mode else 0,do_sample=bool(mode))
                results=tokenizer.batch_decode(y,skip_special_tokens=True)
                for k,(j,s) in enumerate(batch):
                    print(json.dumps([mode,j,results[k*BEAMS:(k+1)*BEAMS]],ensure_ascii=False),
                          file=stream,flush=True)
                    count[mode]+=1
                if i%20==0:print('beams',mode,i,elapsed(),flush=True)
    meta=dict(model=SPEC['revision'],seed=SEED,beams=BEAMS,n=count,scored=sum(z is not None for z in pairs.values()),
              pairs=len(seq),jobs=len(jobs),time_graded=done,seconds=elapsed(),
              gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),torch=torch.__version__)
    Path('large_run.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':run()
