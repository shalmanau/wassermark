"""S38-G. Same AR model setup as S36, original S5-L writer for every message."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch
import transformers

from research.grounded_prose import generate as driver
from research.qwen.q2 import SOURCES, fetch
from wassermark.walsh_local import LocalClasses

LIMIT, TEMP = 482, .75
SPEC = json.loads((Path(__file__).parents[1]/"rewriter4/source.json").read_bytes())
ARMS = ("plain","local","local8","local16")


def verify(rows):
    if (len(rows)!=48 or {(r["source"],r["arm"]) for r in rows}!=
            {(i,a) for i in range(12) for a in ARMS}):
        raise ValueError("48 unique jobs required")
    for i,r in enumerate(rows):
        b = {"local8":8,"local16":16}.get(r["arm"],0)
        if (r["source"]!=i//4 or r["key"]!=380501+i//4 or r["seed"]!=380701+i//4 or
                r["channel"]!=r["arm"] or r["bits"]!=b or
                (b and not 0<=r["payload"]<1<<b) or (not b and r["payload"] is not None)):
            raise ValueError("unexpected treatment or channel")


@torch.inference_mode()
def run(data,models,out,digest):
    start = time.perf_counter()
    torch.manual_seed(381301)
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or driver.digest(data)!=digest:
        raise ValueError("require GPU and pinned prompt data")
    out.mkdir(exist_ok=True,parents=True)
    rows = list(map(json.loads,data.read_bytes().splitlines()))
    verify(rows)
    name = "Qwen3-4B-Instruct-2507"
    SOURCES[name] = SPEC
    path = fetch(models,name)
    fetched = time.perf_counter()
    tok = Tokenizer.from_file(str(path/"tokenizer.json"))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path,local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.float16,attn_implementation="sdpa",device_map="cuda:0").eval()
    net = SimpleNamespace(model=model,device=torch.device("cuda:0"),family="ar",tokenizer=tok)
    classes = {"local": LocalClasses(tok)}
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    print("ready", len(rows), round(loaded-start,2),flush=True)
    for r in rows[:4]:
        warm = dict(r,seed=381307,prompt="Как устроен компас?")
        driver.sample(net,warm,driver.initial(tok,warm),classes,8,TEMP)
    torch.cuda.reset_peak_memory_stats()
    measured = time.perf_counter()
    with (out/"ar.jsonl").open("w") as f:
        for i,r in enumerate(rows,1):
            item = driver.sample(net,r,driver.initial(tok,r),classes,LIMIT,TEMP)
            print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=f,flush=True)
            print(i,r["arm"],item["tokens"],round(item["seconds"],2),flush=True)
    stats = dict(experiment="S38-G",data=digest,revision=SPEC["revision"],
                 counts=Counter(r["arm"] for r in rows),limit=LIMIT,temp=TEMP,
                 top=driver.r2s.base.TOP,device=torch.cuda.get_device_name(0),
                 peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                 fetch=fetched-start,load=loaded-fetched,warm=measured-loaded,
                 run=time.perf_counter()-measured,
                 python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                 transformers=transformers.__version__)
    driver.save(out/"run.json",stats)
    print("done",stats,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
