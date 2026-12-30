"""Private offline model comparisons over public pairs. No sampling."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import gc

import requests
import torch
from transformers import AutoModelForSequenceClassification,AutoModelForCausalLM,AutoTokenizer
from research.meaning_large.pilot import bounded


HERE=Path(__file__).parent
SPECS=json.loads((HERE/'models.json').read_text())


def fetch(spec,folder):
    folder.mkdir(exist_ok=True,parents=True)
    def get(job):
        filename,(digest,size)=job
        path=folder/filename
        if path.exists() and path.stat().st_size==size:
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==digest:return
        url=f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        if size>=64*1024*1024:return bounded(url,path,digest,size=size)
        for query in ('','?download=true','?raw=true','?download=1'):
            try:
                with requests.get(url+query,timeout=(15,35)) as res:
                    res.raise_for_status()
                    if hashlib.sha256(res.content).hexdigest()!=digest:continue
                    path.write_bytes(res.content)
                    return
            except requests.RequestException:continue
        raise RuntimeError('missing '+filename)
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,spec['files'].items()))


def nli(net,tok,batch):
    pair=[(u,v) for s,t in batch for u,v in ((s,t),(t,s))]
    x=tok([u for u,v in pair],[v for u,v in pair],return_tensors='pt',padding=True,
          truncation=False).to('cuda')
    assert x.input_ids.shape[1]<=512
    idx=next(int(i) for i,v in net.config.id2label.items() if v.lower()=='entailment')
    return net(**x).logits.float().log_softmax(-1)[:,idx].reshape(-1,2).cpu().tolist()


def fluency(net,tok,batch):
    # Explicit identical left and right delimiters. All answer tokens scored.
    ids=[[tok.eos_token_id,*tok.encode(s,add_special_tokens=False),tok.eos_token_id] for s in batch]
    x=tok.pad(dict(input_ids=ids),padding=True,return_tensors='pt').to('cuda')
    hidden=net.model(**x,use_cache=False).last_hidden_state
    mask=x.attention_mask[:,1:].bool()
    positions=hidden[:,:-1][mask]
    y=x.input_ids[:,1:][mask]
    scores=[]
    for i in range(0,len(y),96):
        logits=net.lm_head(positions[i:i+96])
        scores.append(-torch.nn.functional.cross_entropy(logits.float(),y[i:i+96],reduction='none'))
    target=torch.zeros_like(mask,dtype=torch.float32)
    target[mask]=torch.cat(scores)
    return [[float(v),len(word)-1] for v,word in zip(target.sum(1).tolist(),ids)]


@torch.inference_mode()
def run():
    t=time.monotonic()
    def clock():return round(time.monotonic()-t,3)
    jobs=json.loads((HERE.parents[1]/'pairs.json').read_bytes())
    torch.manual_seed(114730)
    torch.set_num_threads(2)
    report=dict(jobs=len(jobs),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    print('jobs',len(jobs),flush=True)
    for name in ('nli','qwen'):
        torch.cuda.reset_peak_memory_stats()
        folder=Path('/kaggle/temp')/name
        spec=SPECS[name]
        fetch(spec,folder)
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        tok.padding_side='right'
        first=name=='nli'
        cls=AutoModelForSequenceClassification if first else AutoModelForCausalLM
        net=cls.from_pretrained(folder,local_files_only=True,use_safetensors=True,
            trust_remote_code=False,attn_implementation='eager',dtype=torch.float32 if first else torch.float16).cuda().eval()
        st=clock()
        print('loaded',name,st,flush=True)
        seq=sorted({(s,u) for _,s,u in jobs},key=lambda p:(len(p[0])+len(p[1]),p)) if first else sorted(
            {v for _,s,u in jobs for v in (s,u)},key=lambda p:(len(p),p))
        values={}
        size=12 if first else 16
        for i in range(0,len(seq),size):
            b=seq[i:i+size]
            out=nli(net,tok,b) if first else fluency(net,tok,b)
            values.update(zip(b,out,strict=True))
            if i%960==0:print(name,i,len(seq),clock(),flush=True)
        with Path(name+'.jsonl').open('w') as stream:
            for j,s,u in jobs:
                q=values[(s,u)] if first else [values[s],values[u]]
                print(json.dumps([j,*q],allow_nan=False),file=stream)
        report[name]=dict(unique=len(seq),start=st,end=clock(),model=spec['revision'],
                          peak=torch.cuda.max_memory_allocated())
        print('done',name,clock(),flush=True)
        Path('summary.json').write_text(json.dumps(report,indent=2)+'\n')
        del net,tok,values
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':run()
