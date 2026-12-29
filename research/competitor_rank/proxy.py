"""Public Qwen3 competitor forecasts. No marking variables, raw prompts or raw output."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
from scipy.special import softmax

from research.competitor_rank.restore import items
from research.visible_race.conditional import Public
from research.visible_race.screen import check
from wassermark.local_race import LocalRace, VOCAB
from wassermark.projector import QwenProjector


TOP = 64
TEMPERATURE = .9


def stamp(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<u4").tobytes()).hexdigest()


def alternatives(tok,ids,top,logits):
    """Project raw continuations into canonical classes and remove the observed class."""
    projector = QwenProjector(Public(tok))
    expected = LocalRace.addresses(ids)
    answer = []
    check(top.shape==logits.shape==(len(ids),TOP),"bad proxy dimensions")
    check(np.min(top)>=0 and np.max(top)<VOCAB,"unexpected token range")
    for j,(actual,candidates,scores) in enumerate(zip(ids,top,logits,strict=True)):
        if j==0:
            answer.append({})
            continue
        address,codes = projector(ids[:j],candidates)
        if address!=expected[j]:
            answer.append({})
            continue
        weights = softmax(scores.astype(float)/TEMPERATURE)
        grouped = defaultdict(float)
        for k,w in zip(codes,weights,strict=True):
            if k is not None and k!=actual and w>0:
                grouped[int(k)] += float(w)
        den = math.fsum(grouped.values())
        answer.append({k:w/den for k,w in grouped.items()})
    return answer


def load(path,tok,ids):
    with np.load(path,allow_pickle=False) as data:
        check(str(data["digest"])==stamp(ids),"context changed")
        top,scores = data["candidates"],data["logits"]
        elapsed = float(data["seconds"])
    start = time.process_time_ns()
    result = alternatives(tok,ids,top,scores)
    return result,elapsed,(time.process_time_ns()-start)/1.e9


def forecast(net,ids):
    import torch
    from wassermark.qwen3 import END_TEXT

    check(0<len(ids)<=4096,"empty or excessive context")
    torch.set_num_threads(1)
    tic = time.process_time_ns()
    with torch.inference_mode():
        inp = torch.tensor([[END_TEXT]+list(ids[:-1])],dtype=torch.long)
        hidden = net.model.model(input_ids=inp,use_cache=False).last_hidden_state[0]
        scores,top = [],[]
        for start in range(0,len(ids),32):
            logits = net.model.lm_head(hidden[start:start+32])
            z,idx = torch.topk(logits[:,:VOCAB],TOP,dim=-1)
            scores.append(z.float().numpy())
            top.append(idx.int().numpy())
    return np.concatenate(top),np.concatenate(scores),(time.process_time_ns()-tic)/1.e9


def jobs(folder):
    for name,r in items(folder):
        for view,ids in r["views"].items():
            yield name+"-"+view,ids


def cache(model,source,folder,*,limit=None):
    import torch
    from wassermark.qwen3 import Qwen3, SOURCES

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    t = time.process_time_ns()
    net = Qwen3.load(model,device="cpu",dtype=torch.bfloat16)
    check(net.family=="ar","expect a causal model")
    startup = (time.process_time_ns()-t)/1.e9
    print("loaded",round(startup,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    records = {}
    for i,(tag,ids) in enumerate(source):
        if limit is not None and i>=limit:
            break
        path = folder/(tag+".npz")
        if not path.exists():
            top,scores,elapsed = forecast(net,ids)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,digest=stamp(ids),candidates=top,logits=scores,seconds=elapsed)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as data:
            check(str(data["digest"])==stamp(ids) and data["candidates"].shape==(len(ids),TOP),
                  "wrong context in cache")
            elapsed = float(data["seconds"])
            check(np.isfinite(data["logits"]).all(),"invalid model outputs")
        records[tag] = dict(digest=stamp(ids),n=len(ids),cpu_seconds=elapsed)
        if i<2 or i%12==11:
            print(i+1,len(ids),round(elapsed,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  flush=True)
    result = dict(model=SOURCES["ar"],top=TOP,t=TEMPERATURE,threads=1,dtype="bf16",
                  torch=str(torch.__version__),load_seconds=startup,
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,records=records)
    (folder/"meta.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("done",len(records),round(sum(z["cpu_seconds"] for z in records.values()),2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","paths","folder"):
        p.add_argument(name,type=Path)
    p.add_argument("--limit",type=int)
    args = p.parse_args()
    cache(args.model,jobs(args.paths),args.folder,limit=args.limit)
