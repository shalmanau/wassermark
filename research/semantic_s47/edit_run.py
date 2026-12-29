"""Fixed reader after a blind pair-level equivalence filter. All 4 sources remain."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from wassermark.minilm import MiniLM
from .focus_vectors import embed
from .focus_stats import (ALPHAS, COND, SEEDS, SERIES, TESTS, choices, counts, describe_geometry,
                          outcomes, projected)
from .focus_run import marginal

HERE = Path(__file__).resolve().parent
METHODS = ("focus", "slope", "mean", "neutral", "ideal", "perfect")


def compare(v, valid, source_id):
    lengths = (6, len(v))
    screened = v.copy()
    screened[~valid,1] = v[~valid,0]
    both = {"gated":choices(screened), "all":choices(v)}
    attempts = {k:np.empty((len(SEEDS),len(METHODS),len(lengths),len(TESTS),len(ALPHAS),len(COND)),
                           dtype=np.int64) for k in both}
    for b,seed in enumerate(SEEDS):
        rng = np.random.default_rng([47002,source_id+1000,seed])
        z = projected(v,rng,SERIES)
        for k,(ids,geom) in both.items():
            shared = z.copy()
            if k == "gated":
                shared[~valid,:,1] = shared[~valid,:,0]
            rr = np.random.default_rng([47003,source_id+1000,seed])
            for name, scores in outcomes(shared,ids,geom,rr):
                if name in METHODS:
                    attempts[k][b,METHODS.index(name)] = counts(scores,lengths)
            del shared
        del z
    out = {}
    bounds = {}
    for k,(_,geom) in both.items():
        stats = {}
        for name,g in geom.items():
            if name not in METHODS:
                continue
            key = g["r"].tobytes()
            if key not in bounds:
                bounds[key] = marginal(g, lengths).tolist()
            stats[name] = bounds[key]
        out[k] = dict(series=attempts[k].tolist(), mean=(attempts[k].mean(axis=0)/SERIES).tolist(),
                      geometry={str(n):describe_geometry({name:{f:x[:n] for f,x in g.items()}
                                                         for name,g in geom.items() if name in METHODS})
                                for n in lengths},bounds=stats)
    return out


def evaluate(data, model):
    records, mt = data["pairs"],data["translations"]
    sentences = [[[r["a"],mt[r["a"]]],[r["b"],mt[r["b"]]]] for r in records]
    v = embed(MiniLM(model),sentences)
    reports = []
    for sid in sorted({r["id"] for r in records}):
        rows = [i for i,r in enumerate(records) if r["id"]==sid]
        if [records[i]["segment"] for i in rows] != list(range(len(rows))):
            raise ValueError("Out-of-order segments")
        ok = np.array([records[i]["grade"]=="111" for i in rows])
        result = compare(v[rows],ok,sid)
        print(sid,len(rows),ok.sum(),np.round(np.array(result["gated"]["mean"])[:3,1,0,0]*100,3).tolist(),
              flush=True)
        reports.append(dict(id=sid,model=records[rows[0]]["model"], n=len(rows),
                            approved=int(ok.sum()), **result))
    return dict(methods=list(METHODS),tests=list(TESTS),alpha=list(ALPHAS),seeds=list(SEEDS),
                keys_per_seed=SERIES,lengths=["first 6", "first min(n,9)"],outcomes=list(COND),
                layout=["method","length","test","alpha","outcome"],
                vectors_sha256=hashlib.sha256(v.tobytes()).hexdigest(),reports=reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("--out",type=Path, default=HERE/"edit_scores.json")
    args = cli.parse_args()
    report = evaluate(json.loads(args.data.read_text()),args.model)
    report["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(report,ensure_ascii=False,separators=(",",":"))+"\n")
