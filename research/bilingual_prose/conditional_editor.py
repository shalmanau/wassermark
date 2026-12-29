"""Rao–Blackwellized joint readout, using only the already edited S20c texts."""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri

from .conditional import Active,marginal,paired_tail,subspace
from .optimize import dual,one
from .editor_data import EDITS,read_run
from .editor_tasks import ARMS,HERE,KEYS,TOPICS
from .pilot import render,simple_boundaries
from .prepare import sha
from .reader import Reader,coordinates,split

VIEWS = ("original","marian") + EDITS
ALPHA = (.001,.01)


def source(cache,topic):
    path = cache / f"{topic}-B.json"
    manifest = json.loads((cache / f"{topic}-manifest.json").read_bytes())
    if sha(path) != manifest["B"]["data_digest"]:
        raise ValueError(f"{topic}: missing translation file")
    data = json.loads(path.read_bytes())
    if not all(simple_boundaries(data[k]) for k in ("A","B")):
        raise ValueError("The shared-residual lemma would not apply")
    return data


def unstable(features):
    """Measure equivalent features with distinct floating-point expressions."""
    addresses = set()
    for a,b in features.values():
        for j,(original,translation) in enumerate(zip(a,b,strict=True)):
            for mode in ("A","B","half"):
                first = {}
                for one_a,one_b in zip(original,translation,strict=True):
                    rows = {"A":(one_a,), "B":(one_b,), "half":(one_a,one_b)}[mode]
                    components = set().union(*(row.keys() for row in rows))
                    canonical = tuple((w,round(sum(row.get(w,0.) for row in rows),13))
                                      for w in sorted(components))
                    ordered = tuple(tuple(row.items()) for row in rows)
                    if ordered != first.setdefault(canonical,ordered):
                        addresses.add(j)
    return addresses


def enlarged(problems,columns,slots):
    fixed = np.array([j in slots for j,t in columns])
    if not fixed.any():
        return subspace(problems.values()),fixed
    d = len(columns)
    unit = np.eye(d)[fixed]
    if fixed.all():
        return Active(unit,(0,d),0.,0.,0.),fixed
    projected = [[[v[:,~fixed] for v in group] for group in problem]
                 for problem in problems.values()]
    base = subspace(projected)
    spans = np.zeros((len(base.basis),d))
    spans[:,~fixed] = base.basis
    return Active(np.vstack([unit,spans]),base.shape,base.defect,base.smallest,base.omitted),fixed


def ordered_decision(problem,columns,keys):
    """Same term order as Project.table, even on hard-component duplicates."""
    def tab(j,group):
        values = np.zeros((len(group),len(keys)))
        for i,row in enumerate(group):
            for token,w in row.items():
                values[i] += w*keys[:,columns[j,token]]
        return values
    a,b = [[tab(j,opts) for j,opts in enumerate(group)] for group in problem]
    return {"dual":dual(a,b).choices, "A":one(a),
            "half":one([x+y for x,y in zip(a,b,strict=True)]),
            "plain":np.zeros((len(a),len(keys)),dtype=int)}


def prepare(cache):
    reader = Reader(cache,"hard")
    texts = {topic:source(cache,topic) for topic in TOPICS}
    features = {topic:[[[reader.vector(t) for t in options] for options in data[k]]
                       for k in ("A","B")] for topic,data in texts.items()}
    coords = sorted({(j,t) for problem in features.values() for group in problem
                     for j,options in enumerate(group) for x in options for t in x})
    columns = {t:i for i,t in enumerate(coords)}

    def table(j,options):
        matrix = np.zeros((len(options),len(columns)))
        for i,row in enumerate(options):
            for token,w in row.items():
                matrix[i,columns[(j,token)]] = w
        assert np.allclose((matrix**2).sum(axis=1),1.)
        return matrix

    problems = {topic:[[table(j,opts) for j,opts in enumerate(group)] for group in problem]
                for topic,problem in features.items()}
    slots = unstable(features)
    active,fixed = enlarged(problems,columns,slots)
    keys = np.stack([coordinates(j,t,KEYS) for j,t in coords]).T
    observed = active.project(keys)
    observed[:,fixed] = keys[:,fixed]
    generated = {}
    mismatches = 0
    for topic,problem in problems.items():
        full = ordered_decision(features[topic],columns,keys)
        projected = ordered_decision(features[topic],columns,observed)
        for arm in ARMS:
            for i,seed in enumerate(KEYS):
                x,y = full[arm][:,i],projected[arm][:,i]
                mismatches += int(not np.array_equal(x,y))
                pairs = [tuple(render(texts[topic][k],idx) for k in ("A","B")) for idx in (x,y)]
                if pairs[0] != pairs[1]:
                    raise ArithmeticError(f"Different output after projection: {topic}, {arm}, {seed}")
                generated[topic,arm,seed] = pairs[0]
    if mismatches:
        raise ArithmeticError("Different index on projected table")
    meta = dict(reduced_shape=list(active.shape),rank=len(active.basis),defect=active.defect,
                dimension=len(columns),protected=int(fixed.sum()),slots=sorted(slots),
                smallest=active.smallest,omitted=active.omitted,index_mismatches=mismatches)
    return reader,columns,active,observed,generated,meta


def addressed(reader,columns,text):
    """Retain coordinates on source support; all other mass stays in residual variance."""
    rows = split(text)
    z = np.zeros(len(columns))
    for j,row in enumerate(rows):
        for token,w in reader.vector(row).items():
            col = columns.get((j,token))
            if col is not None:
                z[col] = w/sqrt(len(rows))
    return z,bool(rows)


def score(topic,arm,seed,group,reader,columns,active,seen,generated):
    a,b = generated[topic,arm,seed]
    if group["original"] != a:
        raise ValueError(f"Source mismatch: {topic}, {arm}, {seed}")
    texts = (a,b,group["translate"],group["paraphrase"])
    packed = [addressed(reader,columns,t) for t in texts]
    h = np.stack([row for row,_ in packed])
    valid = np.array([ok for _,ok in packed])
    assert np.allclose(np.sum(h[:2]**2,axis=1),1.)
    projected = h @ active.basis.T
    means = h @ seen[KEYS.index(seed)]
    leverage = np.sum(projected**2,axis=1)
    var = valid.astype(float) - leverage
    cov = h @ h[0] - projected @ projected[0]
    if abs(var[0]-var[1]) > 1e-10 or abs(cov[1]-var[0]) > 1e-10:
        raise ArithmeticError("Broken shared residual")
    direct = np.array([reader.pvalue(t,seed) for t in texts])
    values = {}
    for alpha in ALPHA:
        c = float(-ndtri(alpha))
        q = marginal(c,means,var)
        q_joint = paired_tail(c,means[0],var[0],means,var,cov)
        if abs(q_joint[0]-q[0]) > 1e-7 or abs(q_joint[1]-min(q[0],q[1])) > 1e-7:
            raise ArithmeticError("Original and Marian should have one shared residual")
        q_joint[0], q_joint[1] = q[0],min(q[0],q[1])
        actual = direct <= alpha
        values[alpha] = dict(raw=actual.tolist(),raw_joint=(actual & actual[0]).tolist(),
                             single=q.tolist(),joint=q_joint.tolist())
    return dict(topic=topic,arm=arm,seed=seed,mean=means.tolist(),leverage=leverage.tolist(),
                cov_to_A=cov.tolist(),values=values)


def aggregate(rows):
    results = []
    for topic in (*TOPICS,"all"):
        for arm in ARMS:
            cases = [r for r in rows if r["arm"] == arm and (topic == "all" or r["topic"] == topic)]
            levels = {}
            for alpha in ALPHA:
                arrays = {k:np.stack([r["values"][alpha][k] for r in cases])
                          for k in ("raw","raw_joint","single","joint")}
                q = arrays["joint"]
                levels[alpha] = {
                    **{k:x.sum(axis=0).tolist() for k,x in arrays.items()},
                    "inside":((q > .001) & (q < .999)).sum(axis=0).tolist(),
                    "removed_variance_per_event":(q*(1-q)).mean(axis=0).tolist(),
                }
            leverage = np.stack([r["leverage"] for r in cases])
            results.append(dict(topic=topic,arm=arm,n=len(cases),levels=levels,
                                mean_leverage=leverage.mean(axis=0).tolist()))
    return results


def run(root,cache):
    start = time.process_time()
    _, data = read_run(root)
    reader,cols,active,seen,generated,meta = prepare(cache)
    rows = []
    for (topic,arm,creator), group in data.items():
        for seed in KEYS if creator is None else [creator]:
            rows.append(score(topic,arm,seed,group,reader,cols,active,seen,generated))
    summary = aggregate(rows)
    primary = next(r for r in summary if r["topic"] == "all" and r["arm"] == "dual")
    gate = dict(zip(EDITS,[t >= 6 for t in primary["levels"][.001]["inside"][2:]],strict=True))
    return dict(protocol="07d3c2e",addendum="be2fd34",synthetic="f6d3bec",outputs_sha256=sha(root/"outputs.jsonl"),
                views=VIEWS,projection=meta,gate=gate,summary=summary,rows=rows,
                cpu_s=time.process_time()-start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("cache",type=Path)
    args = ap.parse_args()
    result = run(args.run,args.cache)
    (HERE/"conditional_editor.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["projection"],result["gate"])
    for row in result["summary"]:
        if row["topic"] == "all":
            print(row["arm"],row["levels"][.001])
