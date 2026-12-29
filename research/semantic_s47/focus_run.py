"""Reproduce the WMT23 S47-B screening tables from local vectors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .focus_stats import (ALPHAS, COND, FEATURES, LENGTHS, SEEDS, SERIES, TESTS, choices,
                          convolution, describe_geometry, sample_article)

HERE = Path(__file__).resolve().parent


def marginal(g, lengths=LENGTHS):
    values = np.empty((len(lengths),len(TESTS),len(ALPHAS),2,2))
    for l,n in enumerate(lengths):
        for t,test in enumerate(TESTS):
            for a,alpha in enumerate(ALPHAS):
                for b in (0,1):
                    values[l,t,a,b] = convolution(g["r"][:n,b], alpha, test)
    return values


def run(vectors, lengths=LENGTHS):
    rows = []
    summary = []
    allgeom = []
    marginals = {}
    seen = {}
    for j, v in enumerate(vectors):
        ids,geom = choices(v)
        raw = sample_article(v, j, ids, geom, lengths=lengths)
        summary.append(raw)
        print(j, "MC done", flush=True)
        for k,g in geom.items():
            code = g["r"].tobytes()
            if code not in seen:
                seen[code] = marginal(g, lengths)
            marginals.setdefault(k,[]).append(seen[code])
        rows.append(dict(article=j, pair_indices={k: x.tolist() for k,x in ids.items()},
                         geometry=describe_geometry(geom), counts=raw.tolist()))
        allgeom.append(geom)
    averaged = {k: np.mean(x, axis=0) for k,x in marginals.items()}
    mc = np.stack(summary)
    freq = mc.mean(axis=(0,1)) / SERIES
    print("summary", flush=True)
    for k,j in zip(FEATURES,range(len(FEATURES))):
        print(k,np.round(freq[j,:,0,0]*100,3).tolist(), flush=True)
    return dict(
        layout=dict(counts=["seed","feature","length","test","alpha","outcome"],
                    mean_probability=["feature","length","test","alpha","outcome"],
                    bounds=["length","test","alpha","source_or_transfer","lower_or_upper"]),
        seeds=list(SEEDS), features=list(FEATURES), lengths=list(lengths),
        tests=list(TESTS), alpha=list(ALPHAS), outcomes=list(COND),
        keys_per_series=SERIES, articles=rows,
        geometry={str(n):describe_geometry({k: {field: np.concatenate([g[k][field][:n] for g in allgeom])
                                              for field in allgeom[0][k]}
                                          for k in allgeom[0]}) for n in lengths},
        mean_probability=freq.tolist(),
        bounds={k:x.tolist() for k,x in averaged.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vectors", type=Path)
    cli.add_argument("--out", type=Path, default=HERE / "focus.json")
    args = cli.parse_args()
    with np.load(args.vectors) as data:
        vectors = data["vectors"]
        if vectors.shape != (8,12,4,2,3,384):
            raise ValueError(vectors.shape)
        result = run(vectors)
        result["vectors_sha256"] = hashlib.sha256(vectors.tobytes()).hexdigest()
        result["translations_sha256"] = str(data["translations"])
    args.out.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n", encoding="utf-8")
