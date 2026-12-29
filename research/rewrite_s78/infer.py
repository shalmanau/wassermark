"""Run S80 direction pairs in isolation, initially for the blind sample."""
from __future__ import annotations

import argparse
from pathlib import Path
import resource
from time import process_time, perf_counter

from research.semantic_s80.nli import NLI
from .audit import check_nli, packets, prepare, sample, verify_rows
from .source import HERE, read, save, checksum


def run(models, name, folder):
    if folder.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Text packets must stay outside the repository")
    docs=read(folder/"docs.json")
    rows=read(folder/"pairs.json")
    if checksum(folder/"pairs.json")!=read(folder/"cost.json")["nli_sha"]:
        raise ValueError("Wrong pairing")
    if (folder/f"{name}.json").exists():
        raise ValueError("No replacement of an existing output")
    verify_rows(rows,docs)
    picked=sample(rows, docs, [True]*len(rows))
    positions={(rows[i]["doc"],rows[i]["sentence"],tuple(rows[i]["locations"]))
               for a in picked for i in [a["pair_ids"]["P"]]}
    keep=[j for j,r in enumerate(rows)
          if (r["doc"],r["sentence"],tuple(r["locations"])) in positions]
    members=set(keep)
    order=keep+[j for j in range(len(rows)) if j not in members]
    src=perf_counter()
    start=process_time()
    model=NLI(models,name)
    loaded=process_time()
    result=[None]*len(rows)
    valid=[False]*len(rows)
    early=None
    for seq,i in enumerate(order,1):
        row=rows[i]
        try:
            prob=model(row["src"],row["alt"])
        except ValueError as e:
            if "exceeds the context" not in str(e):
                raise
            prob=None
        result[i]=dict(row,nli=prob)
        valid[i]=check_nli([row],[result[i]])[0]
        if seq==len(keep) and name=="base":
            early=packets(rows,sample(rows,docs,valid))
            prepare(folder,early)
            print("review ready",len(positions),seq,flush=True)
        if seq%100==0:
            print(name, seq, round(process_time()-loaded,2),flush=True)
    end=process_time()
    if name=="base" and early!=packets(rows,sample(rows,docs,valid)):
        raise ValueError("Blind packet changed")
    save(folder/f"{name}.json",result)
    control=[dict(doc=d["doc"],sentence=i,nli=model(s,s))
             for d in docs for i,s in enumerate(d["sentences"])]
    save(folder/f"{name}-self.json",control)
    times=dict(n=len(rows),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               load_cpu_s=loaded-start, pairs_cpu_s=end-loaded, control_cpu_s=process_time()-end,
               wall_s=perf_counter()-src, overflow=sum(j["nli"] is None for j in result))
    print(times,flush=True)
    save(folder/f"{name}-cost.json",times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    p.add_argument("name",choices=("base","mini"))
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    run(args.models,args.name,args.folder)
