"""Private paired S22h-G confirmation. Run the existing R3 writer without reader feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.grounded_prose import generate as r3


DATA = "8c14310cf3df29324b182b6a8ccdbf12fd61dbff5e6d818ffb188dc15c596b6b"
ARMS = ("plain","local8","local16")
KEYS = (22841,22853,22859)
SEED = 228600
LIMIT,TEMP = 384,.75
EXPERIMENT = "S22h-G"


def requests(path):
    if r3.digest(path)!=DATA:
        raise ValueError("unexpected fresh reserve")
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    if len(rows)!=24 or len({r["source"] for r in rows})!=24:
        raise ValueError("expected 24 distinct sources")
    result = []
    for i,r in enumerate(rows):
        for arm in np.random.default_rng([228601,i]).permutation(ARMS).tolist():
            job = r3.request(i,r,arm)
            b = job["bits"]
            payload = int(np.random.default_rng([228602,b,i]).integers(1<<b)) if b else None
            job.update(key=KEYS[i%3],seed=SEED+i,payload=payload)
            result.append(job)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","models","out"):
        p.add_argument(name,type=Path)
    opt = p.parse_args()
    r3.evaluate(requests(opt.data),opt.models,opt.out,digest_data=DATA,limit=LIMIT,temp=TEMP,
                experiment=EXPERIMENT)
