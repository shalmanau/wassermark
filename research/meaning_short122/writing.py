"""Measure compact capacity, actually write and blindly read the five fixed messages."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import re
import resource
import time

from wassermark.meaning_protocol import Found, choose, protected, read
from wassermark.meaning_style import guarded
from wassermark.meaning_text import _pieces, apply, estimate
from .data import documents, dump, metrics, previous
from .context import all_cases
from .measure import read as load

MESSAGES = ("h", "я", "5", "hu", "да")
DET = re.compile("эт(?:от|ого|ому|им|ом|а|ой|ою|у|о|и|их|ими)$")
SCENARIOS = ("editor","parallel","reviewed","spaced")


def additions(doc, rows, mode):
    if mode=="editor":
        return []
    p = _pieces(doc.text)
    original = [i for i,w in enumerate(p.tokens) if DET.fullmatch(w)]
    used, out = set(), []
    last = -100
    for row in sorted(rows,key=lambda r:r["proposal"].start):
        if row["locked"] or row["repair"]:
            continue
        if mode=="parallel":
            if (row["series"]!="D" or not row["stable"] or row["competitive"] or not row["parallel"]):
                continue
        elif row["grade"]!=7:
            continue
        if mode=="spaced" and row["series"]=="A":
            a = bisect_left(p.starts,row["proposal"].start)
            if a-last<48 or any(abs(j-a)<=12 for j in original):
                continue
            last = a
        if mode=="spaced" and row["series"]=="D":
            key = row["uid"].rsplit("/",2)[-2:]
            mark = tuple(key)
            if mark in used:
                continue
            used.add(mark)
        out.append(row["proposal"])
    return out


def send(text,edits,message):
    packet = guarded(text,edits,lambda bank:protected(text,message,bank))
    if not packet:
        packet = guarded(text,edits,lambda bank:choose(text,message,bank,short=False))
    if not packet and len(message)==1:
        packet = guarded(text,edits,lambda bank:choose(text,message,bank,short=True))
    if not packet:
        return
    answer = read(packet.text)
    if (not isinstance(answer,Found) or answer.message!=message or answer.corrected
            or not packet.edits or packet.text!=apply(text,packet.edits)
            or packet.text.count("\n")!=text.count("\n")):
        raise ValueError("A returned packet did not round-trip as ordinary text")
    return answer,packet


def controls(records):
    answer = {}
    for mode in SCENARIOS:
        rows = [r for r in records if r["mode"]==mode]
        counter = Counter()
        for row in rows:
            for k in ("words","options","added","places","gain","all_gain","bits","all_gain_bits","gain_bits"):
                counter[k] += row[k]
            counter["docs"] += 1
            counter["attempts"] += len(MESSAGES)
            counter["any"] += bool(row["results"])
            for hit in row["results"]:
                counter["tentative" if hit["tentative"] else "strong"] += 1
                counter["total"] += 1
        for k in ("gain","all_gain","gain_bits","all_gain_bits"):
            counter[k+"_per100"] = counter[k]*100/counter["words"]
        for k in ("tentative","strong","total"):
            counter[k] += 0
        answer[mode] = {k:round(v,5) for k,v in counter.items()}
    return answer


def run(docs,work,output):
    bank = load(work/"style.json")
    by_doc = defaultdict(list)
    for r in all_cases(work,docs):
        by_doc[r["doc"]].append(r)
    results, examples = [], {}
    start = time.process_time()
    for key,doc in docs.items():
        current = previous(doc,bank)
        clean = [e for e in current if not e.kind.endswith(("-year-case","-year-full"))]
        _,all_places,all_bits = metrics(doc.text,current)
        _,base_places,base_bits = metrics(doc.text,clean)
        for mode in SCENARIOS:
            extra = additions(doc,by_doc[key],mode)
            edits = clean + extra
            options,count,bits = metrics(doc.text,edits)
            _,all_count,full = metrics(doc.text,current+extra)
            row = dict(doc=key,domain=doc.domain,words=doc.words,mode=mode,options=options,
                       added=len(extra),places=count,gain=count-base_places,all_gain=all_count-all_places,
                       bits=bits,gain_bits=bits-base_bits,all_gain_bits=full-all_bits,results=[])
            for msg in MESSAGES:
                pair = send(doc.text,edits,msg)
                if pair:
                    result,packet = pair
                    digest = sha256(packet.text.encode()).hexdigest()
                    row["results"].append(dict(message=msg,method=result.method,
                                               tentative=result.tentative,edits=len(packet.edits),
                                               added=sum(e in extra for e in packet.edits),digest=digest))
                    examples[digest] = dict(doc=key,text=packet.text,message=msg,method=result.method,
                                            edits=[asdict(e) for e in packet.edits])
            results.append(row)
        print(key,round(time.process_time()-start,2),len(examples),flush=True)
    stats = dict(all_docs=controls(results),dev=controls([r for r in results if r["domain"]=="dev"]),
                 news=controls([r for r in results if r["domain"]=="news"]),unique_texts=len(examples))
    dump(work/"packets.json",examples)
    dump(output,dict(summary=stats,docs=results))
    print(stats["all_docs"],round(time.process_time()-start,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("inputs",nargs="+",type=Path)
    opt = cli.parse_args()
    run({d.name:d for d in documents(opt.inputs)},opt.work,opt.output)
