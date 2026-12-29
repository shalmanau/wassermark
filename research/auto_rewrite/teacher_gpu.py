"""S24c. Two first-token teacher judgments, reversing the meanings of A and B."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import transformers

from research.qwen7.split import load,statistics
from wassermark.qwen25 import PAD,chat_text

SYSTEM = (
    "You are a strict English copy editor. Assess a proposed change to the single word "
    "marked by brackets. Accept only if the new word fits naturally and preserves meaning, "
    "degree, factual precision, relationships and technical terms. Reject a change that "
    "introduces a grammar error, a different sense or an awkward expression. "
    "Ignore unrelated errors already in the original. Reject if uncertain. "
    "Reply with a single letter and nothing else."
)


def pair_prompt(r,reverse):
    verdict = "A = reject, B = accept." if reverse else "A = accept, B = reject."
    q = "Original: "+r["original"]+"\nProposed: "+r["proposed"]+"\n"+verdict+"\nVerdict?"
    return chat_text(q,SYSTEM)


def jobs(tok,rows):
    letters = [tok.encode(letter,add_special_tokens=False).ids for letter in ("A","B")]
    if not all(len(x)==1 for x in letters) or letters[0]==letters[1]:
        raise ValueError("the labels are not single distinct tokens")
    tasks = []
    for r in rows:
        for reverse in (False,True):
            q = pair_prompt(r,reverse)
            ids = tok.encode(q,add_special_tokens=False).ids
            if len(ids)>512:
                raise ValueError("unexpectedly long fragment")
            if not tasks:
                for s,t in zip(("A","B"),letters,strict=True):
                    if ids+t!=tok.encode(q+s,add_special_tokens=False).ids:
                        raise ValueError("ambiguous token boundary")
            tasks.append((r["id"],reverse,ids))
    tasks.sort(key=lambda t:len(t[-1]))
    return tasks,[s[0] for s in letters]


def batches(tasks,limit=4096):
    batch = []
    for task in tasks:
        if batch and (len(batch)+1)*len(task[-1])>limit:
            yield batch
            batch = []
        batch.append(task)
    if batch:
        yield batch


@torch.inference_mode()
def score(net,group,letters):
    width = max(len(x) for _,_,x in group)
    device = net.device
    x = torch.tensor([t+[PAD]*(width-len(t)) for _,_,t in group],dtype=torch.long,device=device)
    i = torch.arange(len(group),dtype=torch.long,device=device)
    j = torch.tensor([len(t)-1 for _,_,t in group],dtype=torch.long,device=device)
    # Right pads occur strictly later than this output under causal attention.
    h = net.model.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
    logits = net.model.lm_head(h[i,j]).float()
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("nonfinite first-token logits")
    ranked = logits.argmax(dim=1).tolist()
    pair = logits[:,letters].tolist()
    ps = torch.softmax(logits,dim=-1)[:,letters].tolist()
    result = []
    for (rid,rev,t),top,(a,b),(pa,pb) in zip(group,ranked,pair,ps,strict=True):
        result.append(dict(id=rid,reversed=rev,tokens=len(t),top=top,A=a,B=b,p_A=pa,p_B=pb,
                           margin=b-a if rev else a-b))
    return result


def save(path,data):
    staging = path.with_suffix(".partial")
    staging.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    staging.replace(path)


def run(inp,models,out,digest):
    if hashlib.sha256(inp.read_bytes()).hexdigest()!=digest:
        raise ValueError("unexpected input")
    if torch.cuda.device_count()<2 or transformers.__version__!="4.57.6":
        raise RuntimeError("expected two GPUs and Transformers 4.57.6")
    rows = [json.loads(x) for x in inp.read_text().splitlines()]
    if [r["id"] for r in rows]!=list(range(len(rows))):
        raise ValueError("duplicate or missing ID")
    out.mkdir(exist_ok=True,parents=True)
    devices = [torch.device("cuda:0"),torch.device("cuda:1")]
    start = time.perf_counter()
    net,bridge,details = load(models,"ar",devices)
    tasks,letters = jobs(net.tokenizer,rows)
    manifest = dict(n=len(rows),N=len(tasks),digest=digest,model=details,letters=letters,
                    torch=torch.__version__,transformers=transformers.__version__,
                    tokens=sum(len(t[2]) for t in tasks))
    save(out/"run.json",manifest)
    # Compare one padded score to an unpadded single-query forward pass.
    probe = [tasks[0],tasks[-1]]
    padded = score(net,probe,letters)[0]
    single = score(net,probe[:1],letters)[0]
    manifest.update(probe_padded=padded,probe_single=single,
                    drift=abs(padded["margin"]-single["margin"]))
    before = bridge.calls
    for d in devices:
        torch.cuda.synchronize(d)
        torch.cuda.reset_peak_memory_stats(d)
    started = time.perf_counter()
    n = 0
    with (out/"scores.jsonl").open("x") as f:
        for i,batch in enumerate(batches(tasks),1):
            values = score(net,batch,letters)
            if bridge.calls!=before+i:
                raise RuntimeError("unexpected number of forwards")
            for r in values:
                f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush()
            n += len(values)
            if i%10==0 or n==len(tasks):
                manifest.update(completed=n,batches=i,devices=statistics(devices),
                                inference_s=time.perf_counter()-started,elapsed_s=time.perf_counter()-start)
                save(out/"run.json",manifest)
                print(n,len(tasks),round(manifest["elapsed_s"],1),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
