"""S38-N. Collect known-width tails without saving response text or IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from research.payload_boundary.reader import Double, KEYS, MODES, ALPHAS, known, layout, secret, widths
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload

HERE = Path(__file__).parent
REFERENCE = json.loads((HERE.parent/"word_calibration/data.json").read_bytes())
N = REFERENCE["half"]
GROUPS = ("human","chat","wiki")
LIMIT = 160


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_group(path, group):
    meta = REFERENCE["groups"][group]
    if sha(path) != meta["sha"]:
        raise ValueError(f"{group} checksum")
    rows = json.loads(path.read_bytes())
    if len(rows) != meta["n"] or len(rows) != 2*N:
        raise ValueError("unexpected source length")
    return rows


def compute(tok, src, cache, keys=KEYS):
    profiles = [ProsePayload(tok, secret(k)) for k in keys]
    law = Double()
    cache.mkdir(parents=True, exist_ok=True)
    spec = dict(script=sha(HERE/"reader.py"),inputs=REFERENCE,groups=list(GROUPS),
                keys=list(keys),modes=list(MODES),limit=LIMIT)
    cfg = cache/"params.json"
    if cfg.exists() and json.loads(cfg.read_bytes()) != spec:
        raise RuntimeError("select an unused cache directory")
    cfg.write_text(json.dumps(spec, indent=2)+"\n")
    for group in GROUPS:
        rows = read_group(src/f"{group}.json", group)
        state = cache/f"{group}.npz"
        if state.exists():
            with np.load(state) as z:
                p, size = z["p"], z["size"]
                start, elapsed = int(z["start"]), float(z["elapsed"])
        else:
            p = np.full((2*N,len(keys),len(MODES)), np.nan)
            size = np.zeros((2*N,2),dtype=np.int32)
            start, elapsed = 0, 0.
        tic = time.perf_counter()
        for i in range(start,len(rows)):
            x = layout(tok, rows[i][1], limit=LIMIT)
            if x.wc < 30:
                raise ValueError("source shorter than protocol")
            size[i] = x.wc, x.n
            for j, profile in enumerate(profiles):
                c, _ = widths(profile, x, 8, law)
                p[i,j] = [known(c[m]) for m in MODES]
            if (i+1)%500==0 or i+1 in (100,len(rows)):
                tmp = cache/f".{group}.tmp.npz"
                seconds = elapsed+time.perf_counter()-tic
                np.savez(tmp,p=p,size=size,elapsed=seconds,start=i+1)
                tmp.replace(state)
                print(group, i+1, round(seconds,2), "seconds",flush=True)


def calibrated(p, first):
    """p can be scalar or vector. Each array in first holds sorted p-values."""
    return np.maximum.reduce([np.asarray(p)]+[
        (1+np.searchsorted(a,p,side="right"))/(len(a)+1) for a in first])


def report(cache, keys=KEYS, multiple=54):
    raw = {}
    files = {}
    for group in GROUPS:
        path = cache/f"{group}.npz"
        with np.load(path) as z:
            p = z["p"]
            if int(z["start"]) != 2*N or not np.isfinite(p).all():
                raise RuntimeError("missing observations")
            raw[group] = p
            files[group] = dict(n=len(p),seconds=float(z["elapsed"]),
                                median_bpe=float(np.median(z["size"][:,1])),
                                max_bpe=int(z["size"][:,1].max()),
                                sha256=hashlib.sha256(p.astype("<f8").tobytes()).hexdigest())
    out, first = [], {}
    for j,key in enumerate(keys):
        for k,m in enumerate(MODES):
            samples = [np.sort(raw[g][:N,j,k]) for g in GROUPS]
            first[key,m] = samples
            for group in GROUPS:
                held = raw[group][N:,j,k]
                guard = calibrated(held,samples)
                for alpha in ALPHAS:
                    for mode,values in (("raw",held),("guard",guard)):
                        count = int((values<=alpha).sum())
                        test = binomtest(count,N,p=alpha,alternative="greater")
                        ci = binomtest(count,N).proportion_ci()
                        out.append(dict(key=key,method=m,group=group,rule=mode,
                                        alpha=alpha,n=N,count=count,ci=[ci.low,ci.high],
                                        p=float(test.pvalue),
                                        **{f"p{multiple}":float(min(1.,multiple*test.pvalue))},
                                        calibration_count=int((raw[group][:N,j,k]<=alpha).sum()),
                                        strict_cut=float(min(s[int(alpha*(N+1))-1]
                                                             for s in samples))))
    return dict(shape=[2*N,len(keys),len(MODES)],files=files,observations=out), first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocab",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    opt = parser.parse_args()
    compute(vocabulary(opt.vocab),opt.source,opt.cache)
    result, _ = report(opt.cache)
    opt.output.write_text(json.dumps(result,indent=2)+"\n")
    print("S38-N complete", len(result["observations"]),flush=True)


if __name__=="__main__":
    main()
