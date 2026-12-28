"""One pass over full HC3 for R4, D4d and the family of R5 tests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.combined import CombinedReader, CombinedKey
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import lexical_text

HERE = Path(__file__).parent
KEYS = (3643,3671,3691)
ALPHAS = (.01,.001)
RULES = ("any","equal","support")


def groups(folder):
    info = json.loads((HERE.parent/"sentence_payload/data.json").read_bytes())
    def file(name, expected):
        path = folder / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                raise ValueError(f"{name} changed")
        return path
    orig = file("neg-full.jsonl", info["full_sha256"])
    ctrl = file("neg.jsonl", info["data_sha256"])
    for group in info["groups"]:
        texts = []
        with orig.open("rb") as left, ctrl.open("rb") as right:
            for a,b in zip(left,right,strict=True):
                x,y = json.loads(a),json.loads(b)
                assert x["id"] == y["id"] and " ".join(lexical_text(x[group]).split()[:160]) == y[group]
                texts.append((x[group],y[group]))
        if len(texts) != 6000:
            raise ValueError("Missing documents")
        yield group,texts


def analysis(reader,texts):
    times, costs = [], []
    counts = {str(a):Counter() for a in ALPHAS}
    used = Counter()
    for t, prefix in texts:
        tic = time.process_time_ns()
        scores = reader.evaluate(t)
        d = scores.decide(.001)
        times.append((time.process_time_ns()-tic)/1.e6)
        costs.append(scores.costs.total)
        b6 = (scores.prose if prefix == lexical_text(t) else reader.prose.detect(prefix,alpha=.01))
        b6_p = b6.p if getattr(b6,"reason","") != "tie" else 1.
        for channel in ("examples","order","editorial"):
            used[channel] += getattr(scores.costs,channel)>0
        for a in ALPHAS:
            ctr = counts[str(a)]
            if b6_p <= a:
                ctr["first160"] += 1
                ctr["first160_"+str(b6.bits)] += 1
            if scores.prose.p <= a:
                ctr["prose"] += 1
                ctr["prose"+str(scores.prose.bits)] += 1
            for hit in scores.structured:
                ctr[hit.name] += hit.p <= a
            for rule in RULES:
                hit = d if rule=="support" and a==.001 else scores.decide(a,rule=rule)
                ctr[rule] += hit.detected
                ctr[rule+"_conflict"] += hit.reason == "conflict"
                if hit.detected and rule=="support":
                    ctr["joint"+str(hit.bits)] += 1
    stats = []
    for a in ALPHAS:
        ctr = counts[str(a)]
        for method in ("support","prose","first160"):
            k = ctr[method]
            result = binomtest(k,len(texts),a)
            p = binomtest(k,len(texts),a,alternative="greater").pvalue
            stats.append(dict(alpha=a,rule=method,n=len(texts),count=k,rate=k/len(texts),
                              ci=list(result.proportion_ci()),p_adjusted=min(1.,24*p)))
    return dict(n=len(times),levels=counts,stats=stats,used=used,
                median_ms=statistics.median(times),p95_ms=float(np.percentile(times,95)),
                mean_reserve=statistics.mean(costs))


def run(folder,tok,out,smoke=False):
    tokenizer = vocabulary(tok)
    readers = {seed:CombinedReader(tokenizer,CombinedKey.demo(seed)) for seed in KEYS}
    data = {"keys":KEYS,"groups":[]}
    for group,texts in groups(folder):
        for seed,reader in readers.items():
            reader.detect(texts[0][0])
            sample = texts[:20] if smoke else texts
            details = analysis(reader,sample)
            data["groups"].append(dict(key=seed,group=group,**details))
            print(group,seed,len(sample),round(details["p95_ms"],2),
                  [[s["rule"],s["count"]] for s in details["stats"]], flush=True)
            out.write_text(json.dumps(data,indent=2)+"\n")
    for a in ALPHAS:
        totals = Counter()
        for row in data["groups"]:
            totals.update(row["levels"][str(a)])
        print(a,totals,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","tok","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--smoke",action="store_true")
    run(**vars(p.parse_args()))
