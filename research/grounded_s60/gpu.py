"""S60. Shared sampler with S55. All messages are pre-recorded public tasks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer
import torch
import transformers

from research.trace_s49 import gpu as legacy
from research.live_trial_s55.generate import Trial, TEMP, PAD
from research.grounded_prose import generate as driver
from research.grounded_s60.items import jobs


def check(path, digest, stage):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("workload checksum mismatch")
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    if rows!=list(jobs(stage)) or len(rows)!=len({(r['source'], r['arm']) for r in rows}):
        raise ValueError('bad item set')
    return rows


def record(tok, family, job, prompt, ids, trial, limit, **extra):
    ids=list(map(int,ids))
    s=tok.decode(ids,skip_special_tokens=False).strip()
    if any(v<0 or v>=PAD for v in ids) or '\ufffd' in s.rstrip('\ufffd'):
        raise ValueError("invalid answer")
    attrs={k:v for k,v in job.items() if k not in ('prompt','system','channel')}
    return dict(attrs,model=family,ids=ids,tokens=len(ids),prompt_tokens=len(prompt),
                partial=s.endswith('\ufffd'),text=s.rstrip('\ufffd'),capped=len(ids)==limit,
                sampler_s=trial.sampling,race_s=trial.racing,masked=trial.masked,
                no_previous=trial.no_previous,decisions=trial.decisions,forwards=trial.forward,**extra)


def sample(net, row, prompt, classes, limit, temp):
    if TEMP!=temp:
        raise ValueError('wrong temperature')
    key = row.get("key",635309)
    start=time.perf_counter()
    policy=Trial(net.tokenizer,dict(row,key=key))
    fn=driver.r2s.base.ar if net.family=='ar' else driver.r2s.base.fast
    t=time.perf_counter()
    ids=fn(net,prompt,policy,limit)
    driver.r2s.base.sync(net.device)
    elapsed=time.perf_counter()-t
    if 'id' not in row:
        return {}  # The discarded warm-up is requested by the driver.
    return record(net.tokenizer,net.family,row,prompt,ids,policy,limit,seconds=elapsed,startup_s=t-start)


@torch.inference_mode()
def batch(model, prefixes, policies, device, limit):
    """Same left padding and cache as S49, one independent S55 sampler per answer."""
    if len(prefixes)!=len(policies) or not prefixes or min(map(len,prefixes))<=0:
        raise ValueError('incompatible lengths')
    width=max(map(len,prefixes))
    x=torch.tensor([[PAD]*(width-len(p))+p for p in prefixes],device=device)
    mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prefixes],device=device)
    positions=(mask.cumsum(-1)-1).masked_fill(mask==0,0)
    active=[True]*len(policies)
    data=[[] for _ in policies]
    cache=None
    for pos in range(limit):
        result=model(input_ids=x,attention_mask=mask,position_ids=positions,
                     past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=result.past_key_values
        logits=result.logits[:,-1].detach().float().cpu().numpy()
        new=[PAD]*len(policies)
        for i,policy in enumerate(policies):
            if not active[i]:
                continue
            policy.forward_done(device)
            value=policy.draw(logits[i],pos,data[i])
            if value>=PAD:
                active[i]=False
            else:
                data[i].append(value)
                new[i]=value
        if not any(active):
            break
        x=torch.tensor(new,device=device).unsqueeze(-1)
        mask=torch.cat((mask,torch.tensor(active,device=device,dtype=mask.dtype)[:,None]),dim=1)
        positions=positions[:,-1:]+1
    return data


def ar4(tasks, models, out, meta):
    t=time.perf_counter()
    legacy.SOURCES[legacy.MODEL]=legacy.SPEC
    folder=legacy.fetch(models,legacy.MODEL)
    fetched=time.perf_counter()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    net=transformers.AutoModelForCausalLM.from_pretrained(
        folder,local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.float16,attn_implementation='sdpa',device_map='cuda:0').eval()
    device=torch.device('cuda:0')
    prompts=legacy.prompts(tasks,tok)
    # One question at a time. Never confound the language with padding within a batch.
    n=sum(r['source'].startswith(tasks[0]['lang']+'-01-') for r in tasks)
    if n not in (4,6):
        raise ValueError("unexpected batch")
    limit=legacy.LIMIT
    meta.update(load_s=time.perf_counter()-fetched,fetch_s=fetched-t,revision=legacy.SPEC["revision"],
                batch=n,limit=limit,batches=[],n=0)
    warm=[Trial(tok,dict(job,arm="plain",seed=90001)) for job in tasks[:n]]
    batch(net,prompts[:n],warm,device,2)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured=time.perf_counter()
    with (out/"ar4.jsonl").open("x") as stream:
        for i in range(0,len(tasks),n):
            rows=tasks[i:i+n]
            pts=prompts[i:i+n]
            if len({(r['lang'],r['id']) for r in rows})!=1:
                raise ValueError('mixed batch')
            t=time.perf_counter()
            policies=[Trial(tok,r) for r in rows]
            ids=batch(net,pts,policies,device,limit)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            for r,p,seq,policy in zip(rows,pts,ids,policies,strict=True):
                item=record(tok,"ar4",r,p,seq,policy,limit,batch=i//n)
                print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
            meta['batches'].append(dict(start=i,seconds=elapsed,tokens=sum(map(len,ids))))
            meta.update(n=i+n,peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                        run_including_save_s=time.perf_counter()-measured)
            legacy.save(out/'run.json',meta)
            print("ar4",i+n,"of",len(tasks),round(elapsed,2),flush=True)


def run(inp,models,out,digest,profile,stage,subset):
    tasks=check(inp,digest,stage)
    meta=legacy.begin(profile,digest)
    meta.update(experiment="S60-"+stage,subset=subset)
    out.mkdir(parents=True,exist_ok=False)
    if profile=='ar4':
        ar4([j for j in tasks if j['lang'] in subset.split(",")],models,out,meta)
    elif profile=='paired':
        driver.MODELS=tuple(k for k in driver.MODELS if k in subset.split(","))
        if not driver.MODELS:
            raise ValueError('no eligible model')
        driver.sample=sample
        driver.evaluate([j for j in tasks if j['lang']=='en'],models,out,
                        digest_data=digest,limit=320,temp=TEMP,experiment="S60-paired-"+stage)
    else:
        raise ValueError('unknown profile')
    print("done",profile,stage,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),*sys.argv[4:])
