"""One private two-T4 run. Keep the S33 schedule and exact T1-F controls."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
from research.grounded_prose import generate as driver
from research.clock_race.controls import KGW
from wassermark.word_track_race import TrackRace

cached_kgw=lru_cache(maxsize=4)(KGW)


def sample(net,r,prompt,classes,limit,temp):
    tok=net.tokenizer
    secret=driver.r2s.secret(r["key"])
    arm=r["arm"]
    if arm in ("plain","tracks"):
        trial=driver.r2s.base.Sampler(TrackRace(tok,secret),"plain" if arm=="plain" else "local",r["seed"])
    else:
        trial=driver.clocks.Trial(arm,r["seed"],(classes["clock"],secret),cached_kgw(r["key"]))
    policy=driver.Temperature(trial,temp)
    driver.r2s.base.sync(net.device)
    start=time.perf_counter()
    generate=driver.r2s.base.ar if net.family=="ar" else driver.r2s.base.fast
    ids=generate(net,prompt,policy,limit)
    driver.r2s.base.sync(net.device)
    elapsed=time.perf_counter()-start
    text=tok.decode(ids).strip().rstrip("\ufffd")
    assert "\ufffd" not in text
    meta={k:v for k,v in r.items() if k not in ("system","prompt")}
    return dict(meta,model=net.family,prompt_tokens=len(prompt),text=text,ids=ids,tokens=len(ids),
                capped=len(ids)==limit,seconds=elapsed,sampler=policy.seconds,
                forwards=trial.forwards,decisions=trial.decisions,
                off_prefix=getattr(trial,"off_prefix",getattr(trial,"unavailable",None)),
                entropy=trial.entropy/max(trial.decisions,1))


if __name__=="__main__":
    inp,directory,out=map(Path,sys.argv[1:4])
    if driver.digest(inp)!=sys.argv[4]:
        raise ValueError("Invalid input packet")
    jobs=list(map(json.loads,inp.read_bytes().splitlines()))
    driver.ARMS=("plain","kgw","clockmark","tracks")
    assert Counter(r["arm"] for r in jobs)==dict.fromkeys(driver.ARMS,12)
    driver.sample=sample
    driver.evaluate(jobs,directory,out,digest_data=driver.digest(inp),limit=320,temp=.75,experiment="S36-EN")
