"""S72-B. Local small-family prose without secret information in the prompt."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer
from research.live_trial_s55.generate import Trial, load as load_author, ar
from research.trace_s49.cpu import save
from research.trace_s49.steps import PAD, TOP, TEMP
from wassermark.live_ar import LiveAR, SOURCES
from wassermark.qwen25 import chat_text
from .text import HERE, load
from .orbit import book

LIMIT=288
SAMPLES=(0,1,4,8,11,16)
SYSTEM=("Write a clear, factual answer in English in one coherent paragraph. "
        "Use the two main points and all six supporting details in your notes. "
        "Tell the story naturally in your own words. Do not add any information "
        "beyond the notes. Do not repeat yourself or mention the notes.")


def task(bank,plan):
    extra=[bank["extra"][i] for i in sorted(plan)]
    return bank["question"]+"\n\nMain points\n"+" ".join(bank["core"])+"\n\nSupporting details\n"+" ".join(extra)


def assignments():
    data=load()
    for i,message in enumerate(SAMPLES,1):
        chosen=72100+i
        plan=book(chosen)[message]
        yield dict(id=i,seed=72200+i,arm="plain",key=0,plan=sorted(plan),book=chosen,
                   index=message,system=SYSTEM,prompt=task(data,plan))


def format_input(job,model):
    return chat_text(job["prompt"],job["system"])+("<think>\n\n</think>\n\n" if model=="ar06" else "")


def small_ar(models,meta):
    import llama_cpp
    if llama_cpp.__version__!="0.3.38":
        raise RuntimeError("local llama.cpp changed")
    path=models/"Qwen3-0.6B"/"tokenizer.json"
    h=sha256(path.read_bytes()).hexdigest()
    if h!="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4":
        raise ValueError("tokenizer hash")
    meta.update(source=SOURCES["ar"][2],hashes=[SOURCES["ar"][3]],tokenizer=h,llama_cpp=llama_cpp.__version__)
    return LiveAR(models,model="ar",threads=1),Tokenizer.from_file(str(path)),ar


def run(models,dest,model):
    folder=dest/model
    folder.mkdir(exist_ok=True,parents=True)
    jobs=list(assignments())
    ledger=folder/"run.json"
    meta=dict(experiment="S72-B",model=model,limit=LIMIT,temp=TEMP,top=TOP,threads=1,
              generator=sha256(Path(__file__).read_bytes()).hexdigest(),
              tasks=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest(),
              python=platform.python_version(),numpy=np.__version__)
    if ledger.exists():
        previous=json.loads(ledger.read_bytes())
        if any(previous[k]!=v for k,v in meta.items()):
            raise ValueError("incompatible results")
    begin=perf_counter()
    if model=="ar06":
        net,tok,generate=small_ar(models,meta)
    else:
        net,tok,generate=load_author(models,model,meta)
    meta["load_s"]=perf_counter()-begin
    start=perf_counter()
    warm=tok.encode(format_input(jobs[0],model),add_special_tokens=False).ids
    generate(net,warm,Trial(tok,dict(jobs[0],seed=72200)),8)
    meta["warm_s"]=perf_counter()-start
    print("ready",model,meta["load_s"],meta["warm_s"],flush=True)
    save(ledger,meta)
    for job in jobs:
        path=folder/("%02d.json"%job["id"])
        if path.exists():
            continue
        prompt=format_input(job,model)
        initial=tok.encode(prompt,add_special_tokens=False).ids
        if model=="ar06" and initial!=net.llm.tokenize(prompt.encode(),special=True):
            raise ValueError("Qwen3 input")
        trial=Trial(tok,job)
        stamp=perf_counter()
        ids=list(map(int,generate(net,initial,trial,LIMIT)))
        elapsed=perf_counter()-stamp
        if any(x<0 or x>=PAD for x in ids):
            raise ValueError("non-text output")
        text=tok.decode(ids,skip_special_tokens=False).strip()
        meta["n"]=job["id"]
        meta["peak_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info=dict(id=job["id"],model=model,seed=job["seed"],book=job["book"],index=job["index"],
                  plan=job["plan"],ids=ids,seconds=elapsed,prompt_tokens=len(initial),tokens=len(ids),
                  text=text.rstrip("\ufffd"),partial=text.endswith("\ufffd"),capped=len(ids)==LIMIT,
                  forwards=trial.forward,decisions=trial.decisions,masked=trial.masked,sampling=trial.sampling)
        save(path,info)
        save(ledger,meta)
        print(model,job["id"],len(ids),round(elapsed,2),meta["peak_kib"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("model",choices=("ar06","fast"))
    run(**vars(cli.parse_args()))
