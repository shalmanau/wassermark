"""C3d, six actual DIPPER alternatives per question, reused C3c scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from research.bilingual_prose.prepare import sha
from research.content.geometry import split_text
from wassermark.minilm import MiniLM
from .residual_experiment import (ALPHAS, CHANNELS, DRAWS, FEATURES, POLICIES,
                                  compare, coupled_scores, vector)
from .six_prepare import IDS, VARIANTS, sources

SEED = 873182
PRIOR = {"unequal": np.array([.25,.25,.15,.15,.10,.10]), "uniform": np.full(6,1./6)}


def evaluate(qid, source, encoder):
    views = [[split_text(" ".join(row)) for row in group] for group in source]
    names = list(dict.fromkeys(t for group in views for row in group for t in row if t))
    start = time.process_time()
    vectors = {t:encoder.encode(t) for t in names}
    info = dict(question=qid, inputs=len(names), encode_s=time.process_time()-start,
                lengths=[[len(row) for row in group] for group in views],
                words=[[len(" ".join(row).split()) for row in group] for group in views])
    nonempty = np.array([[all(t.strip() for t in row) for row in group] for group in source])
    if not nonempty[0].all():
        raise ValueError("Missing selected variant")
    good = np.logical_and.accumulate(nonempty,axis=0)[1:]
    for f, name in enumerate(FEATURES):
        rng,a,b = np.random.SeedSequence([SEED,qid,f]).spawn(3)
        encoded = np.stack([vector([vectors[t] for t in row if t],name)
                            for group in views for row in group])
        x, y = encoded[:6],encoded[6:]
        if np.any(np.linalg.norm(x,axis=1) < .99):
            raise ArithmeticError("Missing source vector")
        valid = good & (np.linalg.norm(y,axis=1).reshape(2,6) > .99)
        small,g,z,after = coupled_scores(x,y,np.random.default_rng(rng))
        info[name] = dict(valid=valid.tolist(), source_cosine=(x@x.T)[np.triu_indices(6,1)].tolist(),
                          transfer=np.sum(y.reshape(2,6,-1)*x[None,:,:],axis=2).tolist())
        for (regime,p), seed in zip(PRIOR.items(),(a,b),strict=True):
            info[name][regime] = compare(small,g,z,after,valid,p,seed)
    return info


def collect(rows, feature, regime):
    records = [r[feature][regime] for r in rows]
    response = {}
    for name in POLICIES:
        by_question = [a["policies"][name] for a in records]
        tv = [q["law"]["tv"] for q in by_question]
        combined = {str(alpha): {key:sum(q["rates"][str(alpha)][key] for q in by_question)
                                  for key in CHANNELS} for alpha in ALPHAS}
        law = np.sum([q["law"]["counts"] for q in by_question],axis=0)
        item = dict(mean_tv=float(np.mean(tv)), max_tv=float(max(tv)), counts=law.tolist(),
                    pooled_tv=float(np.sum(np.abs(law/law.sum()-PRIOR[regime]))/2.),
                    rates=combined)
        if name in ("Residual","Narrow"):
            costs = [r["costs"][name] for r in records]
            item.update(extra=float(np.mean([c["extra"] for c in costs])),
                        expected=costs[0]["predicted"],
                        max_gap=max(abs(c["extra"]-c["predicted"]) for c in costs),
                        max_trials=max(c["max_proposals"] for c in costs))
        response[name] = item
    return response


def run(root, model, cache):
    start = time.process_time()
    manifest = json.loads((cache / "manifest.json").read_bytes())
    views = cache / "views-C.json"
    if manifest["C"]["digest"] != sha(views) or tuple(manifest["ids"]) != IDS:
        raise ValueError("Changed cache")
    data = json.loads(views.read_bytes())
    selected = sources(root)
    expected = [list(split_text(x)) for _,_,options in selected for x in options]
    if data["A"] != expected or tuple(manifest["variants"]) != VARIANTS:
        raise ValueError("Changed source")
    for group in data.values():
        assert [len(row) for row in group] == [len(row) for row in expected]
    encoder = MiniLM(model)
    rows = []
    for j,qid in enumerate(IDS):
        source = [data[k][6*j:6*j+6] for k in "ABC"]
        rows.append(evaluate(qid,source,encoder))
        print("completed",qid,len(rows),"of",len(IDS),flush=True)
    stats = {f:{regime:collect(rows,f,regime) for regime in PRIOR} for f in FEATURES}
    n = DRAWS*len(rows)
    p = stats["Slope"]["unequal"]["Residual"]["rates"]["0.01"]
    q = stats["Slope"]["unequal"]["Race"]["rates"]["0.01"]
    gate = dict(clean=p["clean"]/n >= .025, first=p["p1"]/n >= .015,
                joint_first=p["joint_p1"]/n >= .008, margin=(p["joint_p1"]-q["joint_p1"])/n >= .002)
    return dict(protocol="0ae80f7", manifest=manifest, seed=SEED, draws=DRAWS, n=n,
                per_question=rows, stats=stats, gate=gate, cpu_s=time.process_time()-start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","cache"):
        ap.add_argument(name, type=Path)
    result = run(**vars(ap.parse_args()))
    Path(__file__).with_name("six_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["gate"])
