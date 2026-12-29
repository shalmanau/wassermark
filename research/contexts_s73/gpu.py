"""S73. Same GPU kernels and counters as S60, with S68 common-context writer."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

from research.grounded_s60 import gpu as base
from research.live_trial_s55.generate import Trial, secret, TEMP
from research.refine_s68.adapter import Writer, load_common
from research.contexts_s73.items import jobs


def check(path,digest):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("S73 checksum mismatch")
    rows=list(map(json.loads,raw.splitlines()))
    if rows!=list(jobs()) or len(rows)!=108:
        raise ValueError("S73 job mismatch")
    return rows


def policy(tok,job):
    if job["arm"]!="split":
        return Trial(tok,job)
    item=Trial(tok,dict(job,arm="pivot"))
    item.writer=Writer(tok,secret(job["key"]),job["seed"],load_common(job["lang"]))
    return item


@contextmanager
def sampler():
    """Scope the factory override to this single-threaded kernel process."""
    saved=(base.Trial,base.driver.sample)
    try:
        base.Trial=policy
        base.driver.sample=base.sample
        yield
    finally:
        base.Trial,base.driver.sample=saved


def run(inp,models,out,digest,profile):
    tasks=check(inp,digest)
    meta=base.legacy.begin(profile,digest)
    out.mkdir(parents=True,exist_ok=False)
    with sampler():
        if profile=="ar4":
            meta.update(experiment="S73-ar4",subset="ru,en")
            base.ar4(tasks,models,out,meta)
        elif profile=="paired":
            if set(base.driver.MODELS)!={"ar","fast"}:
                raise ValueError("wrong model set")
            base.driver.evaluate([j for j in tasks if j["lang"]=="en"],models,out,
                                 digest_data=digest,limit=320,temp=TEMP,experiment="S73-paired")
        else:
            raise ValueError("wrong S73 profile")
    print("S73",profile,"done",flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),*sys.argv[4:])
