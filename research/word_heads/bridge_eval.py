"""S32b. Compare three certificates on previously used answers. No new keys or outputs."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import sys
import time

import numpy as np

from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary
from wassermark.word_heads import HeadReader
from .bridge import certify
from .trial import HERE,LEVELS,items

KINDS=("S32","one","full")


def examples(root):
    for name,family,marked,text,seed in items(root):
        if marked:
            yield name,family,text,seed
    for family in ("ar","fast"):
        with (root/"paired-prose-v2"/"paired"/(family+".jsonl")).open() as f:
            for r in map(json.loads,f):
                if r['arm']=="local":
                    yield "B5",family,r["text"],r["key"]


def rows(root,tok):
    source=[r for r in json.loads((HERE/"trial.json").read_text())["records"] if r["marked"]]
    source+=json.loads((HERE/"transfer.json").read_text())["records"]
    assert len(source)==84
    tokens=vocabulary(tok)
    readers={}
    for i,((name,family,text,seed),ref) in enumerate(zip(examples(root),source,strict=True)):
        stamp=sha256(text.encode()).hexdigest()
        assert ref["sha"]==stamp and ref["seed"]==seed and ref["model"]==family
        if seed not in readers:
            race=LocalRace(tokens,np.random.default_rng([8,seed]).bytes(32))
            readers[seed]=HeadReader(race)
        reader=readers[seed]
        methods=(lambda:reader.certify(text),lambda:certify(reader,text,1),
                 lambda:certify(reader,text))
        certs=[method() for method in methods]
        assert certs[0].worst==ref["heads"]["worst"]
        for a,b in zip(certs,certs[1:]):
            assert a.clean==b.clean and a.deletion==b.deletion
            assert a.insertion>=b.insertion and a.substitution>=b.substitution
        # Rotate the order of measurement, cache warm for each method.
        time_ms=[[] for _ in methods]
        for j in range(3):
            for r in range(3):
                k=(r+j+i)%3
                start=time.process_time_ns()
                check=methods[k]()
                time_ms[k].append((time.process_time_ns()-start)/1e6)
                assert check==certs[k]
        methods_out={}
        for k,cert,t in zip(KINDS,certs,time_ms,strict=True):
            methods_out[k]=dict(**asdict(cert),worst=cert.worst,median_ms=median(t))
        yield dict(corpus=name,model=family,sha=stamp,seed=seed,methods=methods_out)


def summary(part):
    summaries={}
    for k in KINDS:
        a=[r["methods"][k] for r in part]
        ref=[r["methods"]["S32"] for r in part]
        lower={t:sum(x[t]<y[t] for x,y in zip(a,ref)) for t in
               ("insertion","substitution","worst")}
        by_level={}
        for level in LEVELS:
            counts={t:sum(x[t]<=level for x in a)
                    for t in ("clean","deletion","insertion","substitution","worst")}
            counts["blocked_delete"]=sum(x["clean"]<=level<x["deletion"] for x in a)
            counts["added"]=[r["sha"] for x,y,r in zip(a,ref,part)
                             if x["worst"]<=level<y["worst"]]
            by_level[str(level)]=counts
        summaries[k]=dict(n=len(part),lower=lower,level=by_level,
                          ms50_95=np.percentile([x["median_ms"] for x in a],[50,95]).tolist())
    return summaries


def run(root,tok):
    entries=list(rows(root,tok))
    report=dict(summary={"trial":summary(entries[:60]),"transfer":summary(entries[60:]),
                         "all":summary(entries)},rows=entries)
    print(report["summary"]["all"])
    (HERE/"bridge_eval.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
