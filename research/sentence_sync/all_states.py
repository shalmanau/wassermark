"""Exact S9c coverage. No sampled model probabilities enter this computation."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.word_payload.pilot import source as sky, FROZEN
from .affine import compute
from .pilot import SEEDS,key
from .reader import Sync
from .transfer import source,HASHES


def parse(state,table):
    if table == 16:
        return state,16
    return (state-1,8) if state else (None,0)


def verify(name, seed, table, c, selected, tries, src, r, previous, mixed):
    """Compare with independent direct checks and with the frozen pilot."""
    p = r.base.prepare(src)
    if name == "sky":
        observed = previous["sky"]
    else:
        observed = previous[name]["profiles"]["certified"]["attempts"]
    sampled = {int(i) for i in np.random.default_rng([541198,seed,table,len(src)]).choice(
        len(tries),20,replace=False)}
    archived = {}
    for item in observed:
        if item["seed"] != seed or (item["bits"] == 16) != (table == 16):
            continue
        i = item["value"] if table == 16 else (1 + item["value"] if item["bits"] else 0)
        archived[i] = item
    verified = sorted(sampled | set(archived) |
                      set(map(int,np.flatnonzero((tries == 0) | (tries > 32))[:2])) |
                      {int(np.argmax(tries))})
    for i in verified:
        value,bits = parse(i,table)
        ordinary = p.solve(value,bits=bits)
        assert bool(c.reachable[i]) == (ordinary is not None and c.admissible)
        z = r.certify(src,value,bits=bits,mixed=mixed)
        if 0 < tries[i] <= 32:
            assert z.written is not None
            expected = p.render(c.particular[i] ^ c.flips[selected[i]])
            assert z.written.text == expected and z.attempts == tries[i]
            if i in archived and not mixed:
                assert hashlib.sha256(expected.encode()).hexdigest() == archived[i]["sha256"]
        else:
            assert z.written is None
            if i in archived and not mixed:
                assert "sha256" not in archived[i]
    return dict(random=20, archived=len(archived), checked=len(verified),
                per_state_observations=64*len(src)+33)


def run(out, mixed=False):
    folder = Path(__file__).parent
    previous = json.loads((folder/"transfer.json").read_bytes())
    previous["sky"] = json.loads((folder/"pilot.json").read_bytes())["certificate"]["results"]
    sources = {"sky":sky(),"noise":source("noise")[0],"birds":source("birds")[0]}
    payload = bytearray()
    results = []
    for table in (16,8):
        for name,src in sources.items():
            for seed in SEEDS:
                r = Sync(key(seed))
                start = time.process_time()
                c = compute(r,src,table,mixed=mixed)
                selected, tries, cost = c.winners()
                seconds = time.process_time()-start
                verify_counts = verify(name,seed,table,c,selected,tries,src,r,previous,mixed)
                count = len(tries)
                raw = tries.astype("<u2").tobytes()
                record = dict(material=name,seed=seed,table=table,total=count,
                              n=len(src),width=c.width,rank=c.rank,admissible=c.admissible,
                              alignments=c.alignments,variants=len(c.flips),
                              reachable=int(c.reachable.sum()),cpu_seconds=seconds,
                              verified=verify_counts,
                              trials_hist=dict(sorted(Counter(tries.tolist()).items())),
                              examples_uncovered=list(map(int,np.flatnonzero(
                                  (tries==0) | (tries>32))[:8])),
                              byte_offset=len(payload),sha256=hashlib.sha256(raw).hexdigest(),
                              limits={})
                payload.extend(raw)
                if mixed:
                    old = compute(r,src,table)
                    _, old_tries, old_cost = old.winners()
                    assert np.array_equal(old_tries == 1, tries == 1)
                    shared = ((tries > 0) & (tries <= 32) & (old_tries > 0) & (old_tries <= 32))
                    record["shared"] = dict(n=int(shared.sum()),
                                            previous=float(old_cost[shared].mean()),
                                            mixed=float(cost[shared].mean()))
                    del old
                for limit in (1,4,16,32,"all"):
                    yes = (tries > 0) & (tries <= (len(c.flips) if limit=="all" else limit))
                    record["limits"][limit] = dict(
                        certified=int(yes.sum()), missed=int(count-yes.sum()),
                        mean_cost=float(cost[yes].mean()) if yes.any() else None,
                        max_cost=float(cost[yes].max()) if yes.any() else None,
                        max_tries=int(tries[yes].max()) if yes.any() else None
                    )
                results.append(record)
                print(name,seed,table,c.rank,c.width,len(c.flips),
                      [x["certified"] for x in record["limits"].values()],
                      "max",tries.max(),"cpu",round(seconds,3),"rechecked",verify_counts["checked"],flush=True)
                del c
    binary = out.with_suffix(".u16.gz")
    binary.write_bytes(gzip.compress(bytes(payload),mtime=0))
    data = dict(sources={"sky":FROZEN,**{k:v[0] for k,v in HASHES.items()}},
                observations="little-endian uint16, first success in the specified order; 0 means none",
                first_trial_checksum=hashlib.sha256(payload).hexdigest(),results=results)
    if mixed:
        data["mixed"] = True
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--mixed",action="store_true")
    run(**vars(p.parse_args()))
