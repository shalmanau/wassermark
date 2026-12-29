"""S22 score and power on fixed, previously inspected trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from research.clock_race.frozen import versions
from research.walsh_clock.replay import SEED, decode_prefix, inputs
from wassermark.prose_generate import ProseWriter, vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.visible_race import MASK, MODES, VisibleSampler, events
from wassermark.wordcode import words

LEVELS = (.001,.01)
LENGTHS = (128,256,320)
SOURCES = ("ar","fast","long")
WIDTHS = (0,8,16)
VIEWS = ("clean","forced","delete")
HERE = Path(__file__).parent
REFERENCE = HERE.parent/"walsh_clock/local.json"


def check(ok, error):
    if not ok:
        raise ValueError(error)


def classify(candidate,width,message):
    if not candidate.detected:
        return "absent"
    if candidate.bits!=width:
        return "wrong_width"
    return "right" if candidate.value==message else "wrong_number"


def metrics(reader,writer,source,issued,clean):
    visible = events(writer.ids(source))
    check(len(visible)==len(set(visible)),"repeated lexical event")
    candidates = reader.candidates(source)
    chosen = candidates[writer.field.bits if writer.field else 0]
    width = writer.field.bits if writer.field else 0
    message = writer.field.message if writer.field else None
    stamps = set(visible).intersection(issued)
    gains = [-math.log1p(-writer.uniform(a,b))-1. for a,b in visible]
    n = len(visible)
    check(n>0,"empty normalized sequence")
    info = dict(units=n, words=len(words(source)), issued=len(issued), matched=len(stamps),
                coverage=len(stamps)/n, z=math.fsum(gains)/math.sqrt(n),
                common=len(set(clean).intersection(visible)) if clean is not None else n,
                known_width_max=int(not width or chosen.guess==message))
    result = {str(a):classify(select(candidates,alpha=a),width,message) for a in LEVELS}
    return visible,dict(info=info,verdict=result)


def trial(tok,source,data,width,repeat,mode):
    field,payload,coins,edit = [np.random.default_rng(s) for s in
        np.random.SeedSequence([SEED,source,width,repeat]).spawn(4)]
    key = field.bytes(32)
    message = int(payload.integers(1<<width)) if width else None
    writer = ProseWriter(tok,key,bits=width,value=message)
    reader = ProsePayload(tok,key)
    sampler = VisibleSampler(writer,coins,mode=mode)
    history,parts,issued = [],[],[]
    sep = tok.encode(" ",add_special_tokens=False).ids
    tic = time.process_time_ns()
    for ids,p,order in data:
        out = [MASK]*len(ids)
        marks = [() for _ in out]
        for j in order:
            prefix = history+out[:j]
            out[j] = sampler.draw(p[j],ids[j],prefix)
            marks[j] = sampler.last
        parts.append(out)
        issued.extend(marks)
        history.extend(out+sep)
    elapsed = (time.process_time_ns()-tic)/1.e6
    result = dict(repeat=repeat,ms=elapsed,n=len(issued),units={})
    for length in (64,*LENGTHS):
        # The 64-token call advances the edit stream identically to S5-L.
        raw,_ = decode_prefix(tok,parts,length)
        base,typed,_,removed,forced,_ = versions(tok,raw,edit)
        if length==64:
            continue
        stamps = [e for row in issued[:length] for e in row]
        check(len(stamps)==len(set(stamps)),"reused receipt")
        check(writer.ids(typed)==writer.ids(base) and len(words(typed))==len(words(base)),
              "retyping changed reader input")
        check(len(writer.ids(forced))!=len(writer.ids(base)),"missing forced change")
        orig,initial = metrics(reader,writer,base,stamps,None)
        _,replacement = metrics(reader,writer,forced,stamps,orig)
        _,deletion = metrics(reader,writer,removed,stamps,orig)
        result["units"][str(length)] = dict(clean=initial,forced=replacement,delete=deletion,
                visible_wins=sum(bool(row) for row in issued[:length]),
                pooled=sum(len(row)>1 for row in issued[:length]))
    return result


def aggregate(rows):
    results = {}
    for length in map(str,LENGTHS):
        variants = [r["units"][length] for r in rows]
        fields = {}
        for tag in VIEWS:
            items = [r[tag] for r in variants]
            info = {k:float(statistics.mean(v["info"][k] for v in items)) for k in items[0]["info"]}
            counts = {str(a):Counter(r["verdict"][str(a)] for r in items) for a in LEVELS}
            fields[tag] = dict(info=info,levels=counts)
        results[length] = dict(fields,
            visible_wins=statistics.mean(r["visible_wins"] for r in variants),
            pooled=statistics.mean(r["pooled"] for r in variants))
    return dict(n=len(rows),median_ms=statistics.median(r["ms"] for r in rows),
                tokens=rows[0]["n"],lengths=results)


def concordance(reference,report,source,width):
    old = reference["by_bits"][str(width)][source]["lengths"]
    compared = 0
    for length,row in report["lengths"].items():
        target = old[length]["means"]
        for k in ("words","units","issued","matched"):
            check(row["clean"]["info"][k]==target[k],"S5 replay diverged at "+k)
            compared += 1
        check(row["forced"]["info"]["common"]==target["matched_after_edit"],
              "S5 edit alignment mismatch")
        compared += 1
    return compared


def gate(data,bits,mode,*,confirm=False):
    key = "0.001" if bits==0 else "0.01"
    result = dict(forced=0,clean=0,wrong=0,worst=999)
    for source in SOURCES:
        for length in ("128","256"):
            rows = data[source]
            a = rows[mode]["lengths"][length]
            b = rows["s5"]["lengths"][length]
            for view in ("clean","forced"):
                u,v = a[view]["levels"][key],b[view]["levels"][key]
                x = u.get("right",0)-v.get("right",0)
                result[view] += x
                if view=="forced":
                    result["worst"] = min(result["worst"],x)
                    for tag in ("wrong_number","wrong_width"):
                        result["wrong"] += u.get(tag,0)-v.get(tag,0)
    result["pass"] = (result["forced"] >= (12 if confirm else 8)
                      and result["clean"] >= (6 if confirm else 4)
                      and result["wrong"] <= (2 if confirm else 1)
                      and (confirm or result["worst"] >= -3))
    return result


def choose(gates):
    passed = [m for m,g in gates.items() if g["pass"]]
    return (max(passed,key=lambda m:(gates[m]["forced"],gates[m]["clean"],-MODES.index(m)))
            if passed else None)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(tokenizer,trace,extended,folder,out,confirm=None):
    data,hashes = inputs(tokenizer,trace,extended)
    ref = json.loads(REFERENCE.read_bytes())
    check(hashes==ref["sha256"] and tuple(s for s,_ in data)==SOURCES,"data mismatch")
    tok = vocabulary(tokenizer)
    todo,prior = {b:MODES for b in WIDTHS},None
    if confirm:
        prior = json.loads(confirm.read_text())
        todo = {int(b):("s5",r["chosen"]) for b,r in prior["by_bits"].items() if r["chosen"]}
        check(prior["hashes"]==hashes and todo,"nothing qualified")
    repeats = list(range(32,64)) if prior else list(range(16))
    folder.mkdir(exist_ok=True,parents=True)
    total = dict(stage="confirm" if prior else "screen",seed=SEED,repeats=repeats,
                 hashes=hashes,reference=digest(REFERENCE),checked=0,by_bits={},
                 previous=digest(confirm) if prior else None)
    for width,modes in todo.items():
        by_source = {}
        for i,(name,group) in enumerate(data):
            by_mode = by_source[name] = {}
            for mode in modes:
                path = folder/f"{total['stage']}-{width}-{name}-{mode}.json"
                if not path.exists():
                    rows = [trial(tok,i,group,width,j,mode) for j in repeats]
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rows,allow_nan=False))
                    tmp.replace(path)
                rows = json.loads(path.read_bytes())
                check([r["repeat"] for r in rows]==repeats,"inconsistent repeats")
                result = aggregate(rows)
                if width and mode=="s5" and prior is None:
                    total["checked"] += concordance(ref,result,name,width)
                by_mode[mode] = result
                print(width,name,mode,round(result["median_ms"],2),flush=True)
        gates = {mode:gate(by_source,width,mode,confirm=bool(prior)) for mode in modes[1:]}
        total["by_bits"][str(width)] = dict(data=by_source,gates=gates,chosen=choose(gates))
        out.write_text(json.dumps(total,indent=2,allow_nan=False)+"\n")
        print(width,gates,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","trace","extended","folder","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--confirm",type=Path)
    run(**vars(p.parse_args()))
