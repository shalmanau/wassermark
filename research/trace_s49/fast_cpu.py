"""S49-D. Pin Fast-dLLM v2 1.5B, reusing the 7B reveal policy on CPU."""
from __future__ import annotations

import argparse
import platform
from pathlib import Path
import json
import resource
import time

import numpy as np
import torch
import transformers

from research.paired_prose.run import fast, SUBBLOCK, THRESHOLD
from wassermark.live_diffusion import _load
from wassermark.qwen25 import SOURCES
from .audit import check_text, digest, verify_rows, opportunities, ProjectedRace, QwenProjector
from .blind import HERE, read
from .cpu import save
from .gpu import Recorder, finish, prompts
from .steps import LIMIT, TOP, TEMP

MODEL = "Fast_dLLM_v2_1.5B"


def jobs():
    return [r for r in read(HERE/'questions.jsonl') if r['lang']=='en' and r['style']=='existing']


def run(folder,out):
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(490053)
    torch.set_num_threads(1)
    if transformers.__version__!="4.57.6" or SUBBLOCK!=8 or THRESHOLD!=.90:
        raise ValueError("Wrong Fast environment")
    started = time.perf_counter()
    net = _load(folder/MODEL)
    tok = net.tokenizer
    requests = jobs()
    initial = prompts(requests,tok)
    meta = dict(experiment="S49-D",model=MODEL,revision=SOURCES[MODEL]["revision"],threads=1,
                workload=digest((HERE/'questions.jsonl').read_bytes()),load_s=time.perf_counter()-started,
                python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                limit=LIMIT["fast"],top=TOP,temperature=TEMP,threshold=THRESHOLD,subblock=SUBBLOCK,
                quantization="CPU dynamic int8",transformers=transformers.__version__)
    start = time.perf_counter()
    fast(net,initial[0],Recorder(490053),8)
    meta["warm_s"] = time.perf_counter()-start
    print("ready",meta["load_s"],meta["warm_s"],flush=True)
    save(out/"run.json",meta)
    with (out/"fast.jsonl").open("x") as stream:
        for i,(job,prompt) in enumerate(zip(requests,initial,strict=True),1):
            rec = Recorder(job["seed"])
            t0 = time.perf_counter()
            ids = fast(net,prompt,rec,LIMIT["fast"])
            elapsed = time.perf_counter()-t0
            row = finish(out,"fast",job,tok,prompt,ids,rec,LIMIT["fast"])
            row["seconds_including_trace"] = elapsed
            check_text(tok,row,job)
            verify_rows(rec.arrays(),row)
            print(json.dumps(row,ensure_ascii=False),file=stream,flush=True)
            print(i,job["id"],row["tokens"],row["forwards"],round(elapsed,2),flush=True)
            meta.update(n=i,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            save(out/"run.json",meta)


def audit(models,out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(models/MODEL/"tokenizer.json"))
    project = QwenProjector(ProjectedRace(tok,bytes(32)))
    results = {}
    for job,row in zip(jobs(),read(out/'fast.jsonl'),strict=True):
        check_text(tok,row,job)
        with np.load(out/row["file"],allow_pickle=False) as data:
            records = verify_rows(data,row)
        results[row["id"]] = opportunities(project,row,records)
    files = {f.name:digest(f.read_bytes()) for f in out.iterdir() if f.suffix in (".npz",".json",".jsonl")}
    save(HERE/"audit_fastcpu.json",dict(files=files,rows=results))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('models',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--check',action='store_true')
    a = cli.parse_args()
    if not a.check:
        run(a.models,a.out)
    audit(a.models,a.out)
