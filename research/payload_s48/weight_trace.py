"""One real path per question. Fit lexical covariates without seeing the test fold."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from wassermark.prose_generate import vocabulary

from .code import LAW, W, symbols
from .conditional import geometry, projection_bound, signal
from .predict import corpus, Fit, quantize
from .race import Projection
from .trace import LEVELS, REPEATS, WIDTHS, project_trace
from .weight_law import limits

RULES = ("C", "W", "N", "oracle", "oracle_next")


@dataclass
class Observation:
    group: str
    question: int
    capped: bool
    file: str
    sha: str
    x: np.ndarray
    d: np.ndarray
    w: np.ndarray

    @property
    def fold(self):
        return self.question%3

    @property
    def n(self):
        return len(self.d)


def observe(root, tok, book):
    paths = ["answers.jsonl"] if (root/"answers.jsonl").exists() else ["ar.jsonl", "fast.jsonl"]
    labels = [json.loads(row) for f in paths for row in (root/f).read_text().splitlines()]
    projection = Projection(tok)
    result = []
    for i,item in enumerate(sorted(labels,key=lambda x:(x["model"],x["id"]))):
        stem = root/item["file"]
        lang, q, style = item["id"].split("-")
        case = ("ar4","ar","fast").index(item["model"])
        print(i, item["file"], file=sys.stderr, flush=True)
        with np.load(stem,allow_pickle=False) as data:
            state = project_trace(data,item,projection)
        n,tape = state.n,state.tapes["C"]
        rng = np.random.default_rng([484801,case,i])
        times = tape.times(rng.random((REPEATS,n)),rng.exponential(size=(REPEATS,n)))
        feat = book.features(item["text"])
        result.append(Observation("-".join((item["model"],lang,style)),int(q),item["capped"],
                        item["file"],hashlib.sha256(stem.read_bytes()).hexdigest(),
                        feat,signal(tape),W[symbols(times)]))
    return result


def unweighted(w, alpha):
    total, high = w.sum(axis=1),w.max(axis=1, initial=0)
    out = {}
    for b in WIDTHS:
        bounds = LAW.threshold_bounds(w.shape[1],b,alpha,total,high)
        out[str(b)] = {k:float(np.mean(x)) for k,x in bounds.items()}
    return out


def evaluate(row, fits):
    n, d = row.n, row.d
    results = {}
    for name in RULES:
        if name=="C":
            a = np.ones(n,dtype=int)
        elif name in fits:
            a = fits[name].weights(row.x)
        else:
            a = quantize(row.d, fits["W"].baseline)
        metrics = {}
        for alpha in LEVELS:
            if name=="C":
                score = unweighted(row.w,alpha)
            else:
                score = limits(a,row.w,alpha,neighbor=name in ("N","oracle_next"))
            metrics[str(alpha)] = score
        metrics["geometry"] = geometry(d,a)
        metrics["counts"] = np.bincount(a,minlength=3).tolist()
        if name in fits:
            prediction = fits[name].raw(row.x)
            metrics["mse"] = float(np.mean((d-prediction)**2)) if n else None
            metrics["linear"] = geometry(d,prediction)
            metrics["bound"] = projection_bound(d,fits[name].design(row.x))
        results[name] = metrics
    return dict(group=row.group,q=row.question,capped=row.capped,file=row.file,sha=row.sha,
                n=n,upper=float(np.linalg.norm(d.clip(0.))/np.std(W)),results=results)


def crossfit(records):
    rows, models = [], {}
    for name in sorted(set(r.group for r in records)):
        group = [r for r in records if r.group==name]
        if sorted(r.question for r in group)!=list(range(1,13)):
            raise ValueError("all twelve questions required")
        models[name] = {}
        for fold in range(3):
            train = [r for r in group if r.fold!=fold]
            x = np.concatenate([r.x for r in train])
            d = np.concatenate([r.d for r in train])
            fits = {k:Fit.train(x,d,neighbor=k=="N") for k in ("W","N")}
            models[name][fold] = {k:v.params() for k,v in fits.items()}
            for row in group:
                if row.fold == fold:
                    rows.append(evaluate(row,fits))
        print("crossfit",name,flush=True,file=sys.stderr)
    return rows,models


def summarize(rows):
    out = []
    for group in sorted(set(r["group"] for r in rows)):
        for mode in ("all","range"):
            pick = [r for r in rows if r["group"]==group and (mode=="all" or 70<=r["n"]<=200)]
            if not pick:
                continue
            one = dict(group=group,leg=mode,n=len(pick),upper=float(np.mean([r["upper"] for r in pick])),
                       words=sum(r["n"] for r in pick),capped=sum(r["capped"] for r in pick))
            for name in RULES:
                sub = [r["results"][name] for r in pick]
                metrics = dict(geometry=float(np.mean([v["geometry"] for v in sub])),
                               counts=np.sum([v["counts"] for v in sub],axis=0).tolist())
                if name in ("W","N"):
                    for k in ("linear","bound","mse"):
                        valid = [v[k] for v in sub if v[k] is not None]
                        metrics[k] = float(np.mean(valid)) if valid else None
                for a in map(str,LEVELS):
                    for b in map(str,WIDTHS):
                        metrics[b+"_"+a] = {k:float(np.mean([v[a][b][k] for v in sub]))
                                            for k in sub[0][a][b]}
                one[name] = metrics
            out.append(one)
    return out


def jobs(tok, table, root, path):
    obs = observe(root,tok,table)
    rows, fits = crossfit(obs)
    summary = summarize(rows)
    data = dict(repeats=REPEATS,table=table.report(),rows=rows,summary=summary,models=fits)
    path.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    for x in summary:
        if x["leg"]!="range":
            continue
        print(x["group"], x["n"], x["words"],"oracle upper",round(x["upper"],2))
        for rule in RULES:
            v = x[rule]
            print(rule, round(v["geometry"],2),round(v.get("bound",0),2), v["counts"],
                  [round(v[f"{b}_0.01"]["robust_low"],3) for b in WIDTHS],flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("tok")
    arg.add_argument("opus",type=Path)
    arg.add_argument("root",type=Path)
    arg.add_argument("output",type=Path)
    opt = arg.parse_args()
    tok = vocabulary(opt.tok)
    jobs(tok,corpus(tok,opt.opus),opt.root,opt.output)
