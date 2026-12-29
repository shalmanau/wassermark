"""Reproduce the S21b bounds. No substitution candidates or original texts are logged."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import resource
import time

from research.joint_payload.negative import load
from research.sender_check.evaluate import (
    ANSWERS, R4, REFERENCE, describe, require, verified)
from research.sender_check.replacement import ReplacementCheck, LEVELS, SCALE
from research.paired_prose.evaluate import variants as en
from research.gfusion.scoring import variants as ru
from wassermark.combined import CombinedKey
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_local import cell
from wassermark.walsh_clock import scores
from wassermark.wordcode import words


def verify_variant(out,packet,reader,row,version):
    bits,value = row["bits"],row["value"]
    tokens = words(row["text"])
    new = words(version)
    edited = [i for i,(old,after) in enumerate(zip(tokens,new,strict=True)) if old!=after]
    require(len(edited)<=1,"wrong edit type")
    if not edited:
        return "same"
    i = edited[0]
    segment = reader.local.tok.encode((" " if i else "")+new[i],add_special_tokens=False).ids
    units = reader.local.ids(version)
    k = len(segment)
    if k>packet.groups.low.shape[1]:
        return "long"
    idx = (i,k-1)
    left,right = packet.starts[i],packet.ends[i]
    require(units==packet.ids[:left]+segment+packet.ids[right:],"boundary mismatch")
    require(len(units)==packet.groups.units[idx],"length mismatch")
    events = list(zip(reader.local.addresses(units),units,strict=True))
    gamma = math.fsum(-math.log1p(-reader.local.uniform(a,t)) for a,t in events)*SCALE
    hist = {cell(a,t):1 for a,t in events}
    data = {}
    if bits==0:
        actual = gamma
    else:
        data[0] = gamma
    for b,f in reader.encoders.items():
        spectrum = scores(*f.tables(hist),b)
        if b==bits:
            actual = int(spectrum[value])
            spectrum[value] = -1
        data[b] = int(spectrum.max())
    require(packet.groups.low[idx]<=actual,"invalid target bound")
    for b,x in data.items():
        require(x<=packet.groups.high[b][idx]<=packet.broad.high[b][idx],"invalid rival bound")
    if k==1 and segment[0] not in packet.ids[right:-1]:
        require(packet.fresh.low[idx]<=actual,"fresh target mismatch")
        for b,x in data.items():
            require(x<=packet.fresh.high[b][idx],"fresh rival mismatch")
    for level,g in out.items():
        if g["full"][k-1]==3:
            d = reader.detect(version,alpha=float(level))
            require(d.detected and (d.bits,d.value)==(bits,value),"false certificate")
    return "checked"


def details(reader,row,ref):
    t = time.process_time_ns()
    report,packet = reader.evaluate(row["text"],row["bits"],row["value"])
    elapsed = (time.process_time_ns()-t)/1.e6
    require(all((str(a) in report)==bool(ref["outcomes"]["S5/"+str(a)]["clean"].get("right"))
                for a in LEVELS),"unmodified decision differs")
    validation = {}
    if packet is not None:
        bank = en if row["model"]=="fast" else ru
        for tag,text in bank(row["text"],reader.reader.local):
            group = tag.split("_")[0]
            if group not in ("sub","forced"):
                continue
            mode = verify_variant(report,packet,reader.reader,row,text)
            validation.setdefault(group,Counter())[mode]+=1
        if row["natural"] is not None:
            mode = verify_variant(report,packet,reader.reader,row,row["natural"])
            validation.setdefault("natural",Counter())[mode]+=1
    for level,data in report.items():
        every = ref["outcomes"]["S5/"+level]["every"]
        data["delete"] = every.get("right",0)==sum(every.values())
    return dict(model=row["model"],arm=row["arm"],question=row["question"],strict=row["grade"]=="1111",
                ms=elapsed,validation=validation,report=report)


def summary(rows):
    results = {}
    validation = {}
    for r in rows:
        for kind,count in r["validation"].items():
            validation.setdefault(kind,Counter()).update(count)
    for level in map(str,LEVELS):
        groups = results[level] = {}
        for r in rows:
            panel = groups.setdefault(r["model"]+"/"+r["arm"],{})
            for k in (1,3,6):
                cell = panel.setdefault(k,Counter())
                cell["total"] += 1
                if level in r["report"]:
                    d = r["report"][level]
                    cell["initial"] += 1
                    cell["threshold"] += int(d["groups"][k-1]>=1)
                    cell["same_width"] += int(d["groups"][k-1]>=2)
                    cell["broad"] += int(d["broad"][k-1]==3)
                    cell["groups"] += int(d["groups"][k-1]==3)
                    cell["full"] += int(d["full"][k-1]==3)
                    cell["also_delete"] += int(d["full"][k-1]==3 and d["delete"])
                    cell["strict"] += int(d["full"][k-1]==3 and r["strict"])
    return results,validation


def run(tok,out):
    source = verified(R4/"answers.json",ANSWERS)
    ref = verified(R4/"evaluation.json",REFERENCE)["details"]
    require(len(source)==len(ref)==48,"incomplete R4")
    vocab = load(tok)
    readers = {k:ReplacementCheck(ProsePayload(vocab,CombinedKey.demo(k).prose))
               for k in sorted({r["key"] for r in source})}
    records = []
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for j,(r,b) in enumerate(zip(source,ref,strict=True)):
        if r["arm"]=="plain":
            continue
        records.append(details(readers[r["key"]],r,b))
        if j%8==7:
            print(len(records),"/36",flush=True)
    stats,checked = summary(records)
    initial = [r for r in records if r["report"]]
    result = dict(source=ANSWERS,reference=REFERENCE,k=6,n=len(records),
                  ms=describe([r["ms"] for r in initial]),
                  rss_before_kib=rss,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  validation=checked,groups=stats,records=records)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["ms"],checked,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
