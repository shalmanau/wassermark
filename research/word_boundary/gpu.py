"""One private S36 GPU pass. The packed file hashes also enter the output manifest."""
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
from research.clock_race import paired as clocks
from research.clock_race.controls import KGW
from research.qwen.q2 import SOURCES,fetch
from wassermark.clock_race import Classes
from wassermark.word_track_race import TrackRace

LIMIT=482
TEMP=.75
SPEC=json.loads((Path(__file__).parents[1]/"rewriter4/source.json").read_bytes())


def sample(net,r,classes,kgw,limit):
    tok=net.tokenizer
    init=driver.initial(tok,r)
    secret=driver.r2s.secret(r["key"])
    arm=r["arm"]
    if arm in ("plain","tracks"):
        trial=driver.r2s.base.Sampler(TrackRace(tok,secret),"plain" if arm=="plain" else "local",r["seed"])
    else:
        trial=clocks.Trial(arm,r["seed"],(classes,secret),kgw[r["key"]])
    policy=driver.Temperature(trial,TEMP)
    driver.r2s.base.sync(net.device)
    start=time.perf_counter()
    ids=driver.r2s.base.ar(net,init,policy,limit)
    driver.r2s.base.sync(net.device)
    elapsed=time.perf_counter()-start
    text=tok.decode(ids).strip().rstrip("\ufffd")
    assert "\ufffd" not in text
    meta={k:v for k,v in r.items() if k not in ("system","prompt")}
    return dict(meta,model="ar",prompt_tokens=len(init),text=text,ids=ids,tokens=len(ids),
                capped=len(ids)==limit,seconds=elapsed,sampler=policy.seconds,
                forwards=trial.forwards,decisions=trial.decisions,
                entropy=trial.entropy/max(trial.decisions,1))


@torch.inference_mode()
def run(data,models,out,digest):
    start=time.perf_counter()
    torch.manual_seed(635271)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    out.mkdir(exist_ok=True,parents=True)
    assert driver.digest(data)==digest
    rows=list(map(json.loads,data.read_bytes().splitlines()))
    counts=Counter(r["arm"] for r in rows)
    assert counts==dict.fromkeys(("plain","tracks","clockmark","kgw"),12)
    name="Qwen3-4B-Instruct-2507"
    SOURCES[name]=SPEC
    path=fetch(models,name)
    fetched=time.perf_counter()
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    model=transformers.AutoModelForCausalLM.from_pretrained(
        path,local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.float16,attn_implementation="sdpa",device_map="cuda:0").eval()
    net=SimpleNamespace(model=model,device=torch.device("cuda:0"),family="ar",tokenizer=tok)
    classes=Classes(tok)
    kgw={k:KGW(k) for k in {r['key'] for r in rows}}
    torch.cuda.synchronize()
    loaded=time.perf_counter()
    print("ready",len(rows),round(loaded-start,2),flush=True)
    for r in rows[:4]:
        sample(net,dict(r,seed=635277,prompt="Как устроен компас?"),classes,kgw,8)
    torch.cuda.reset_peak_memory_stats()
    measured=time.perf_counter()
    with (out/"ar.jsonl").open("w") as f:
        for i,r in enumerate(rows,1):
            item=sample(net,r,classes,kgw,LIMIT)
            print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=f,flush=True)
            print(i, r["arm"],item["tokens"],round(item["seconds"],2),flush=True)
    stats=dict(experiment="S36",data=digest,revision=SPEC["revision"],counts=counts,limit=LIMIT,temp=TEMP,
               top=driver.r2s.base.TOP,device=torch.cuda.get_device_name(0),
               peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
               fetch=fetched-start,load=loaded-fetched,warm=measured-loaded,run=time.perf_counter()-measured,
               python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
               transformers=transformers.__version__)
    driver.save(out/"run.json",stats)
    print("done",stats,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
