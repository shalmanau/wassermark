"""One-thread S21a replay against R4 and both unmodified decision functions."""
from __future__ import annotations

import argparse
from collections import Counter
import functools
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from research.certmark import native
from research.joint_payload.negative import load
from wassermark.combined import CombinedKey, CombinedReader
from wassermark.sender_check import SenderCheck, LEVELS
from wassermark.walsh_clock import LAW, scores, tail
from wassermark.wordcode import words

HERE = Path(__file__).parent
R4 = HERE.parent/"ordinary_prose"
ANSWERS = "4f0c588da48245fd31a32d88473d9871dc942b0d54ec89da0193a6c4f6f1a16a"
REFERENCE = "3beda19b771caa9fff1b550bd9139578c231362bb7c603bb47b7f14867d87049"
SEED = 21001
METHODS = ("direct","direct_cpp","cached","cached_cpp","combined","combined_cpp")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verified(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest, "R4 file changed")
    return json.loads(raw)


def texts(text):
    tokens = words(text)
    yield text
    for j in range(len(tokens)):
        yield " ".join(tokens[:j]+tokens[j+1:])


def benchmark(r, reader, engine, random):
    text = r["text"]
    b = SimpleNamespace(s5=reader.prose)
    cpp = functools.partial(native.fast, engine)
    standard = SenderCheck(reader.prose)
    accelerated = SenderCheck(reader.prose, transform=cpp)
    combined = SenderCheck(reader, transform=cpp)
    observed,elapsed = {},{}
    for index in random.permutation(len(METHODS)):
        method = METHODS[index]
        tail.cache_clear()
        tic = time.process_time_ns()
        if method=="direct":
            v = [reader.prose.detect(t,alpha=.01) for t in texts(text)]
        elif method=="direct_cpp":
            v = [native.evaluate(b,t,"joint",engine)[1] for t in texts(text)]
        elif method=="cached":
            v = standard.audit(text)
        elif method=="cached_cpp":
            v = accelerated.audit(text)
        elif method=="combined":
            v = [reader.evaluate(t) for t in texts(text)]
        else:
            v = combined.audit(text)
        elapsed[method] = (time.process_time_ns()-tic)/1.e6
        observed[method] = v

    orig = observed["direct"]
    audit = observed["combined_cpp"]
    require(observed["direct_cpp"]==orig, "direct C++ mismatch")
    for mode in ("cached","cached_cpp","combined_cpp"):
        got = observed[mode]
        readings = [got.original,*got.edits]
        require([m.prose for m in readings]==orig,"S5 scores or decisions differ")
        if mode=="combined_cpp":
            require([m.combined for m in readings]==observed["combined"],"R5 mismatch")

    # This check is intentionally outside the timing window.
    checked = 0
    def verify(u,x,width):
        nonlocal checked
        v = scores(u,x,width)
        require(np.array_equal(v,cpp(u,x,width)), "integer spectra differ")
        checked += len(v)
        return v
    duplicate = SenderCheck(reader.prose,transform=verify).audit(text)
    require(duplicate==observed["cached"],"inconsistent replay")
    return audit, elapsed, checked


def classify(row, pair):
    if pair is None:
        return "absent"
    if row["arm"]=="plain":
        return "false"
    return "right" if pair==(row["bits"],row["value"]) else "wrong"


def summarize(row,audit,ref):
    require(all(row[k]==ref[k] for k in ("model","arm","question")),"R4 order")
    out = {}
    for mode in ("S5","R5"):
        for level in LEVELS:
            name = mode+"/"+str(level)
            initial,*all_edits = [item.reported(alpha=level,profile=mode)
                                   for item in (audit.original,*audit.edits)]
            clean = classify(row,initial)
            every = Counter(classify(row,m) for m in all_edits)
            r = ref["outcomes"][name]
            require(r["clean"]=={clean:1} and r["every"]==every,
                    "archive counts disagree")
            good = "absent" if row["arm"]=="plain" else "right"
            consistent = clean==good and every[good]==len(all_edits)
            if row["arm"]!="plain":
                require(audit.certifies(row["bits"],row["value"],alpha=level,profile=mode)
                        ==consistent,"decision inconsistent with reference")
            out[name] = dict(clean=clean,every=every,all=consistent,
                             all_strict=consistent and row["grade"]=="1111")
    return out


def describe(x):
    y = np.array(x)
    return dict(median=float(np.median(y)),p90=float(np.quantile(y,.9)),maximum=float(y.max()))


def summary(data):
    group = {}
    for condition in data[0]["out"]:
        counts = group[condition] = {}
        for r in data:
            t = r["out"][condition]
            tag = r["model"]+"/"+r["arm"]
            c = counts.setdefault(tag, Counter())
            c.update({"n":1,t["clean"]:1,"all":int(t["all"]),"strict":int(t["all_strict"]),
                      "edits":sum(t["every"].values()),"edit_wrong":t["every"]["wrong"]})
    ms = {m:describe([r["ms"][m] for r in data]) for m in METHODS}
    relative = {}
    for a,b in (("direct","cached"),("direct","direct_cpp"),("direct","cached_cpp"),
                ("direct_cpp","cached_cpp"),("combined","combined_cpp")):
        relative[a+"/"+b] = describe([r["ms"][a]/r["ms"][b] for r in data])
    return dict(n=len(data),edits=sum(v["words"] for v in data),groups=group,
                values_checked=sum(v["checked"] for v in data),
                distinct=sum(v["distinct"] for v in data),
                occurrences=sum(v["occurrences"] for v in data),
                all_ms=ms,speedup=relative,passed=relative["direct/cached_cpp"]["median"]>=5.)


def run(tok, out):
    source = verified(R4/"answers.json",ANSWERS)
    ref = verified(R4/"evaluation.json",REFERENCE)["details"]
    require(len(source)==len(ref)==48,"incomplete R4")
    vocab = load(tok)
    readers = {r["key"]:CombinedReader(vocab,CombinedKey.demo(r["key"])) for r in source}
    random = np.random.default_rng(SEED)
    longest = max(len(readers[r["key"]].prose.local.ids(t)) for r in source for t in texts(r["text"]))
    LAW.sf(longest,1)
    records,detected_wrong = [],False
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as tmp:
        engine = native.compile_walsh(tmp)
        for j,(r,b) in enumerate(zip(source,ref,strict=True)):
            require(hashlib.sha256(r["text"].encode()).hexdigest()==r["sha256"],"R4 text")
            reader = readers[r["key"]]
            audit, elapsed, checked = benchmark(r,reader,engine,random)
            result = summarize(r,audit,b)
            if r["model"]=="ar4" and r["arm"]=="8" and r["value"]==249:
                for profile in ("S5","R5"):
                    require(audit.original.reported(alpha=.01,profile=profile)==(8,207),
                            "unexpected archive outcome")
                    require(not SenderCheck(reader).certifies(
                        r["text"],8,249,alpha=.01,profile=profile),"incorrect initial accepted")
                detected_wrong = True
            records.append(dict(model=r["model"],arm=r["arm"],question=r["question"],
                words=len(audit.edits),checked=checked,ms=elapsed,out=result,
                distinct=audit.distinct_events,occurrences=audit.occurrences))
            if j%8==7:
                print(j+1,"/48",flush=True)
    require(detected_wrong,"249/207 case missing")
    result = summary(records)
    result.update(source=ANSWERS,reference=REFERENCE,rejected_249=detected_wrong,seed=SEED,
                  warm_n=longest,rss_before_kib=rss,
                  rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  python=platform.python_version(),numpy=np.__version__,
                  compiler=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip(),
                  flags=native.speed.FLAGS, records=records)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["all_ms"], result["speedup"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
