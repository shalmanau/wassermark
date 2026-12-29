"""One blind edit, five mechanical positions per type and every possible word deletion."""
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
from wassermark.wordcode import words, lexical_text
from research.paired_prose.evaluate import variants as english
from research.gfusion.scoring import variants as russian
from .blind import decode
from .run import KEYS, MODES

LEVELS=(.01,.001)
RULES=("S5","R5")


def views(row,reader):
    raw=row['text']
    bank=english if row['model']=="fast" else russian
    for name,value in bank(raw,reader.prose.local):
        yield name.split("_")[0],value
    if row["natural"] is not None:
        yield "natural",row["natural"]
    norm=words(raw)
    for i in range(len(norm)):
        yield "every"," ".join(norm[:i]+norm[i+1:])


def classify(row,hit,present):
    if not present:
        return "absent"
    if row["arm"]=="plain":
        return "false"
    return "right" if (hit.bits,hit.value)==(row["bits"],row["value"]) else "wrong"


def results(row,reader):
    labels={r+"/"+str(a):{} for r in RULES for a in LEVELS}
    durations=[]
    for group,text in views(row,reader):
        t=time.process_time_ns()
        scores=reader.evaluate(text)
        durations.append((time.process_time_ns()-t)/1e6)
        for a in LEVELS:
            hit=scores.decide(a)
            for k,trial,found in [("S5",scores.prose,scores.prose.p<=a),("R5",hit,hit.detected)]:
                label=classify(row,trial,found)
                labels[k+"/"+str(a)].setdefault(group,Counter())[label]+=1
    assert len(durations)==22+len(words(row['text']))+int(row['natural'] is not None)
    for key in labels:
        assert labels[key]["clean"]==labels[key]["typed"] or key.startswith("R5")
    return dict(model=row['model'],arm=row["arm"],question=row["question"],outcomes=labels,
                count=len(durations),median_cpu_ms=statistics.median(durations))


def aggregate(rows,records):
    records=[d['outcomes'] for d in records]
    info=dict(n=len(rows),seconds=round(sum(r['meta']['seconds'] for r in rows),3),
              median_words=statistics.median(r['n'] for r in rows),
              median_s=statistics.median(r['meta']["seconds"] for r in rows),
              missing_edits=sum(r['natural'] is None for r in rows),
              strict=sum(r['grade']=="1111" for r in rows),
              criteria=[sum(r['grade'][i]=="1" for r in rows) for i in range(4)],
              tests={})
    for key in records[0]:
        stats={}
        for d,r in zip(records,rows,strict=True):
            orig=d[key]["clean"].get("right",0)
            for edit,vals in d[key].items():
                b=stats.setdefault(edit,Counter())
                n=sum(vals.values())
                b.update(vals)
                b["n"]+=n
                b["strict_right"]+=int(r['grade']=="1111")*vals.get("right",0)
                b["kept"]+=orig*vals.get("right",0)
                b["can_keep"]+=orig*n
                b["all"]+=orig*(vals.get("right")==n)
        c=stats["clean"]
        record=dict(stats)
        record["joint_ci"]=list(binomtest(c["strict_right"],c["n"]).proportion_ci())
        record["gate"]=bool(c["strict_right"]>=4 and
            all(s["wrong"]==0 and 5*s["kept"]>=4*s["can_keep"] for s in stats.values()))
        info["tests"][key]=record
    return info


def analyze(rows,tok,destination):
    readers={k:CombinedReader(tok,CombinedKey.demo(k)) for k in KEYS}
    data=[]
    for row in rows:
        assert hashlib.sha256(row['text'].encode()).hexdigest()==row['sha256']
        data.append(results(row,readers[row['key']]))
        if len(data)%8==0:
            print("read",len(data),"of",len(rows),flush=True)
    total=[]
    for m in ("ar4","fast"):
        for arm in MODES:
            idx=[i for i,r in enumerate(rows) if (r['model'],r['arm'])==(m,arm)]
            assert len(idx)==6
            entry=aggregate([rows[i] for i in idx],[data[i] for i in idx])
            total.append(dict(model=m,arm=arm,**entry))
            test=entry['tests']['S5/0.01']
            print(m,arm,"strict",entry["strict"],"right",test["clean"].get("right",0),
                  "both",test["clean"]["strict_right"],"natural",test.get("natural",{}).get("right",0),
                  "forced",test["forced"].get("right",0),"all-deletions",test["every"]["all"],flush=True)
    obj=dict(groups=total,details=data)
    destination.write_text(json.dumps(obj,indent=2)+"\n")
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","grades","tok","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[r for i in range(6) for r in decode(a.source,a.grades,i).values()]
    (a.out/"answers.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    analyze(rows,vocabulary(a.tok),a.out/"evaluation.json")
