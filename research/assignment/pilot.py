"""H5a. Multi30K validation / exploratory pilot. No held-out efficacy claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from wassermark.assignment import (Plan, assign_items, slot_key, slot_scores, null_table,
    evidence_log, calibrated_pvalue, transform, reassignment_pvalue, diagonal_pvalue, e_to_p)
from wassermark.semantic import detect_order, watermark_order, order_key

ALPHAS = (.01,.001)
KEYS = (2027,2039,2053)
L = 12


def null_check():
    ref = null_table(9,L,draws=19999,seed=37001)
    sample = null_table(9,L,draws=60000,seed=80971)
    p = calibrated_pvalue(sample,ref)
    out = {}
    for alpha in ALPHAS:
        rate = float(np.mean(p<=alpha))
        # Two independent finite samples contribute to uncertainty in the tail.
        se = (alpha*(1-alpha)*(1/len(ref)+1/len(sample)))**.5
        out[alpha] = dict(n=len(sample), reference=len(ref), hits=int((p<=alpha).sum()),
                          rate=rate,z=(rate-alpha)/se)
        assert abs(rate-alpha)<5*se
    return out


def evaluate(paths):
    data = {field: np.load(paths / f"{field}.npy")[:84*L].reshape(84,L,-1)
            for field in ("en","de","fr","alt")}
    assert all(v.shape == (84,L,384) for v in data.values())
    rng = np.random.default_rng(27012)
    masks = np.asarray([rng.permutation(L)[:3] for _ in range(84)])
    shuffles = np.asarray([rng.permutation(L) for _ in range(84)])
    timings = {}
    refs = {m: null_table(m,L,draws=19999,seed=37001) for m in (9,L)}
    reports = []
    rng_cal = np.random.default_rng(9801)
    for seed in KEYS:
        g = order_key(seed,384)
        key = slot_key(seed,L,384)
        for label in ("en","de","fr","alt","delete","de_delete","shuffle"):
            start = clock()
            stats = {}
            n = 0

            def record(name, vals):
                matrix = stats.setdefault(name, np.zeros((2,2),dtype=int))
                assert np.isfinite(vals).all()
                matrix[:] += np.asarray(vals)[:,None] <= np.asarray(ALPHAS)[None,:]

            for i, x in enumerate(data["en"]):
                y = data[{"shuffle":"en","delete":"en","de_delete":"de"}.get(label,label)][i]
                n += 1
                def use(ids):
                    if ids is None:
                        return None
                    if label.endswith("delete"):
                        ids = ids[~np.isin(ids,masks[i])]
                    if label=="shuffle":
                        ids = ids[shuffles[i]]
                    return y[ids]
                input_order = np.arange(L)
                original = use(input_order)
                order = watermark_order(x,g)
                record("rank", [detect_order(use(s),g).pvalue for s in (input_order,order)])
                for whiten, method in ((True,"W"),(False,"R")):
                    tic = clock()
                    order = assign_items(x,key,whiten=whiten)
                    if label=="en" and seed==KEYS[0]:
                        timings.setdefault(method+"_assign_ms",[]).append((clock()-tic)*1000)
                    assert order is not None and np.array_equal(np.sort(order),input_order)
                    positive = use(order)
                    t0 = clock()
                    s1 = slot_scores(positive,key,whiten=whiten)
                    e1 = evidence_log(s1)
                    if method=="W":
                        _ = calibrated_pvalue(e1,refs[len(positive)])
                    if label=="en" and seed==KEYS[0]:
                        timings.setdefault(method+"_score_ms",[]).append((clock()-t0)*1000)
                    s0 = slot_scores(original,key,whiten=whiten)
                    assert s0 is not None and s1 is not None
                    s = np.stack((s0,s1))
                    e = np.array([evidence_log(s0),e1])
                    if method=="W":
                        record("W_dp",calibrated_pvalue(e,refs[len(positive)]))
                    # Raw row geometry requires fresh conditional draws per set.
                    # Restrict the expensive reference to the primary key and DE.
                    elif label in ("de","de_delete") and seed==KEYS[0]:
                        raw = transform(original,whiten=False)
                        # Row permutation can change the statistic, but both
                        # nulls can share *key draws*, not a table in old order.
                        m = len(raw)
                        _, _, vt = np.linalg.svd(raw,full_matrices=False)
                        vectors = rng_cal.standard_normal((1999,len(vt),L))
                        p = []
                        for a,obs in zip([original,positive],e,strict=True):
                            b = transform(a,whiten=False) @ vt.T
                            reference = np.sort(evidence_log(b @ vectors))
                            p.append(calibrated_pvalue(obs,reference))
                        record("R_dp_1999",p)
                    record(method+"_e",e_to_p(e))
                    record(method+"_diag",diagonal_pvalue(s))
                    record(method+"_refit",[reassignment_pvalue(z) for z in s])
                    if method=="R" and seed==KEYS[0]:
                        for tau in (1.5,3.):
                            tc = clock()
                            vals = [e_to_p(evidence_log(z,Plan(tau),conditional=True)) for z in s]
                            if label=="en":
                                timings.setdefault("C_score_ms",[]).append((clock()-tc)*500)
                            record(f"C_{tau:g}",vals)
            metrics = {k:{str(alpha):{"tp":int(v[1,j]),"fp":int(v[0,j])}
                          for j,alpha in enumerate(ALPHAS)} for k,v in stats.items()}
            reports.append(dict(seed=seed,condition=label,lists=n,results=metrics))
            print(seed,label,round(clock()-start,2),{k:v[:,0].tolist() for k,v in stats.items()},flush=True)
    time_summary = {k:dict(median=float(np.median(v)),p90=float(np.quantile(v,.9)),n=len(v))
                    for k,v in timings.items()}
    primary = {r["condition"]:r["results"] for r in reports if r["seed"]==KEYS[0]}

    def tpr(condition,method):
        return primary[condition][method]["0.01"]["tp"]/84
    pass_w = (tpr("de","W_dp")>=.85 and tpr("de_delete","W_dp")>=.35
              and tpr("de_delete","W_dp")-tpr("de_delete","W_diag")>=.15
              and tpr("shuffle","W_dp")<=.10)
    pass_c = {method:tpr("de",method)>=.6 and time_summary["C_score_ms"]["median"]<50
              for method in ["C_1.5","C_3"]}
    return dict(purpose="exploratory pilot only",primary_seed=KEYS[0],pass_w=pass_w,pass_c=pass_c,
                reference_size=19999,slots=12,elapsed_ms=time_summary,results=reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    checks = null_check()
    print(checks,flush=True)
    report = evaluate(args.cache)
    report["null_check"] = checks
    print(report["pass_w"],report["pass_c"],report["elapsed_ms"])
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
