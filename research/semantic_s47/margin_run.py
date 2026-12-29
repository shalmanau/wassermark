"""S47-D. Exhaust all choices and all keys on the four previously reviewed answers."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np

from wassermark.minilm import MiniLM
from .circle_run import original_questions
from .focus_vectors import embed
from .sign_rank import context_features, signs, rank_weights, margins

HERE = Path(__file__).resolve().parent
ALPHA = (.01,.001)


def analyze(source, translated):
    """Columns are positions. Samples are allowed complete answers, input 0 is unchanged."""
    n = source.shape[-1]
    keys = signs(n)
    u = keys[:,None,:]
    budgets = {a:rank_weights(n,a) for a in ALPHA}
    ranks = tuple(sorted(set.union(*(set(x) for x in budgets.values()))))
    rr = margins(source[None,:,:]*u, ranks)
    tt = margins(translated[None,:,:]*u, ranks)
    raw = np.argmax(keys @ source.T,axis=1)
    report = {}
    ix = np.arange(len(keys))

    def rates(r, t, chosen):
        x,y = r[ix,chosen], t[ix,chosen]
        selected_source = source[chosen]
        selected_target = translated[chosen]
        delta = np.max(np.abs(selected_source-selected_target),axis=1)
        certified = x>delta
        if np.any(certified & (y<=-1e-10)):
            raise ArithmeticError("Feature certificate failed")
        return {"source":float(np.mean(x>0)), "transfer":float(np.mean(y>0)),
                "both":float(np.mean((x>0)&(y>0))),
                "certified":float(np.mean(certified))}

    for a,mixture in budgets.items():
        total = {}
        for k, weight in mixture.items():
            r,t = rr[:,:,ranks.index(k)],tt[:,:,ranks.index(k)]
            top = np.argmax(r,axis=1)
            picked = np.where(r[ix,top] > 0,top,0)
            control = np.where(r[ix,raw] > 0,raw,0)
            for name,ids in (("primary",picked),("raw",control),("neutral",np.zeros(len(keys),int))):
                vals = rates(r,t,ids)
                if name not in total:
                    total[name] = dict.fromkeys(vals,0.)
                for key,x in vals.items():
                    total[name][key] += weight*x
            best = ((r>0)&(t>0)).any(axis=1)
            total["oracle_both"] = total.get("oracle_both",0.) + weight*float(best.mean())
            if not np.all((r[ix,picked] > 0) == (r.max(axis=1)>0)):
                raise ArithmeticError("Wrong selection")
        report[str(a)] = total
    c,s = np.sign(source),np.sign(translated)
    stable = np.all(c==s,axis=1)
    return dict(mean_abs_source=float(np.abs(source).mean()),same_sign=float(np.mean(c==s)),
                distinct_signs=len(np.unique(c,axis=0)), sign_match_paths=int(stable.sum()),
                distinct_bilingual_signs=len(np.unique(c[stable],axis=0)),power=report)


def replay(doc, v, n):
    allowed = [[0] if r[0][0]==r[1][0] else [0,1] for r in doc[:n]]
    variants = np.array(list(product(*allowed)))
    all_features = []
    for channel in (0,1):
        inputs = v[np.arange(n),variants,channel]
        all_features.append(context_features(inputs[:,:,2],inputs[:,:,0],inputs[:,:,1]))
        del inputs
    x,y = all_features
    return dict(n=n,variants=len(variants),features={k:analyze(x[k],y[k]) for k in x})


def run(model):
    docs = original_questions()
    encoder = MiniLM(model)
    vectors = {i:embed(encoder,x) for i,x in docs.items()}
    del encoder
    rows = []
    for i,doc in docs.items():
        for n in (6,len(doc)):
            packet = replay(doc,vectors[i],n)
            rows.append(dict(id=i,**packet))
            print(i,n,{k:[round(100*p,3) for p in (v["power"]["0.01"]["primary"]["source"],
                                                    v["power"]["0.01"]["primary"]["both"],
                                                    v["power"]["0.01"]["oracle_both"])]
                        for k,v in packet["features"].items()},flush=True)
    return {"data_sha256":hashlib.sha256((HERE/"edit_mt.json").read_bytes()).hexdigest(),
            "answers":rows}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"margin_scores.json")
    args = cli.parse_args()
    args.out.write_text(json.dumps(run(args.model),indent=2,ensure_ascii=False)+"\n")
