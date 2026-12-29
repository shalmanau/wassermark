"""S24-G. Compare the frozen transmission codes independently of quality scores."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import shutil
import numpy as np

from .audits import join
from .drafts import HERE, dump, load
from .evaluate import compare, blind, stats, SEEDS
from .external import key, payload
from .internal import compact, material

METHODS = ("S24","S12-A","S12-A5","S24-W","pair")


def run(folder,main):
    docs = material(HERE/"external_masked.jsonl")
    methods = METHODS[:1] if main else METHODS[1:]
    rows,targets = compare(docs,methods=methods,key_fn=key,payload_fn=payload)
    out = "external_results" if main else "external_controls"
    compact(HERE/(out+".jsonl"),rows)
    summary = stats(rows,methods=methods)
    for r in summary:
        if r["model"]=="all" and r["alpha"]==.001:
            print(r["method"],r["b"],r["pass_count"],r.get("mean_ms"),r.get("lower"),
                  r.get("upper"))
    if main:
        blind(docs,targets,folder)
        split(folder)
        return
    rows.extend(material(HERE/"external_results.jsonl"))
    report = stats(rows,methods=METHODS)
    comparisons = paired(report)
    dump(HERE/"external_report.json",dict(stats=report,byte=comparisons))
    print(comparisons)


def split(folder):
    pairs = load(folder/"pairs.json")
    links = load(folder.parent/(folder.name+"-link.json"))
    for j in (0,1):
        # Even-numbered source questions were audited in packet 1, now in packet 2.
        part = folder/str(2-j)
        part.mkdir(exist_ok=True,parents=True)
        packet = [r for r,l in zip(pairs,links,strict=True) if l["id"]%2==j]
        dump(part/"pairs.json",packet)
        shutil.copyfile(HERE/"PAIR_RUBRIC.md",part/"RUBRIC.md")
        print("review folder",part,"N",len(packet))


def paired(report):
    """Two-sided sign flips on the 12 *questions*, then Holm among 2 controls."""
    y = {r["method"]:np.asarray(r["per_source"],dtype=int) for r in report
         if r["alpha"]==.001 and r["model"]=="all" and r["b"]==8}
    assert all(len(v)==12 and np.all((0<=v)&(v<=6)) for v in y.values())
    signs = np.array(list(product((-1,1),repeat=12)),dtype=int)
    rows = []
    for c in ("S12-A5","S24-W"):
        d = y["S24"]-y[c]
        p = float(np.mean(np.abs(signs@d)>=abs(d.sum())))
        rows.append(dict(control=c,difference=d.tolist(),rate=float(d.sum()/72),p=p))
    smaller,larger = sorted(rows,key=lambda a:a["p"])
    smaller["holm"] = min(1.,2*smaller["p"])
    larger["holm"] = max(smaller["holm"],larger["p"])
    return rows


def review(folder):
    reviews = []
    for i in ("1","2"):
        packet = load(folder/i/"pairs.json")
        grades = load(folder/i/"grades.json")
        if [r["id"] for r in packet]!=[r["id"] for r in grades]:
            raise ValueError("review packet order altered")
        reviews.extend(grades)
    dump(folder/"grades.json",sorted(reviews,key=lambda r:r["id"]))
    output = HERE/"external_reviews.json"
    join(folder,output)
    reviewed = load(output)
    labels = load(HERE/"source_report.json")["rows"]
    tech = material(HERE/"external_results.jsonl")
    ok = [r for r in tech if r["alpha"]==.001 and r["b"]==8 and
          r["seed"]==SEEDS[0] and r["success"]]
    hits = {r["id"] for r in ok}
    assert hits=={r["id"] for r in reviewed["rows"] if r["b"]==8 and r["seed"]==SEEDS[0]}
    for r in reviewed["rows"]:
        r["source_ok"] = labels[r["id"]]["ok"]
        r["first_byte"] = r["id"] in hits
    for model in ("ar","fast","all"):
        candidates = [r for r in reviewed["rows"] if
                      model=="all" or (model=="ar")==bool(r["id"]<12)]
        first = [r for r in candidates if r["first_byte"]]
        summary = {}
        for k,rset in (("if_available",candidates),("byte_single_key",first)):
            summary[k] = dict(n=len(rset),sources=sum(r["source_ok"] for r in rset))
            for kind in ("admissible","strict"):
                summary[k].update({kind:sum(r[kind] for r in rset),
                                   kind+"_with_source":sum(r[kind]*r["source_ok"] for r in rset)})
        reviewed[model] = summary
        print(model,summary)
    dump(output,reviewed)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("main","controls","review"))
    args = p.parse_args()
    if args.mode=="review":
        review(args.folder)
    else:
        run(args.folder,main=args.mode=="main")
