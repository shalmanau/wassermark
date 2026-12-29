"""S22d. Compare sender-side sentence boundaries with the complete original."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import numpy as np

from research.gfusion.scoring import variants as ru_edits
from research.paired_prose.evaluate import forced as en_edits
from research.qwen7.segmentation import boundaries
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload
from wassermark.sender_delta import FastSenderCheck
from wassermark.wordcode import words


ROOT = Path(__file__).parents[1]
SEED = 22901
LEVELS = (.01,.001)
RULES = ("full", "last", "first125", "rescue", "early")
RU_SHORT = re.compile(r"(?<![А-Яа-яЁё])(?:[А-Яа-яЁё]|др|тд|тп|рис|напр|см|гг|руб|мин|тыс|млн|млрд|проф|стр|техн|прим)\.$",re.I)
HASHES = {
    "edits-v1/r2/pilot.jsonl":"65af68ca95393e3e99ffbffad60ee746e1cc12f7ec8b3ede5ecda5a812a4e6bc",
    "edits-v1/r2/r3.jsonl":"c37bb7d3acd0c925292dce5793923b102e89ca09bb2422a8355ee28eec01ed45",
    "results/qwen7-prose-v1/qwen7/ar.jsonl":"dc393ae5781ea4c80feb476203a8df092d810ed664d8d6032e768869505aaeaa",
    "results/qwen7-prose-v1/qwen7/fast.jsonl":"3ef9018434d50f3d4b5321d2b573abd43fe51f0c5c64d82df86f289af6d7130e",
    "results/grounded-prose-v1/r3/ar.jsonl":"29cd38e3cdaaae840334b76e42c4de21fa85d30e2e6e0f690c10c34537f8c65b",
    "results/grounded-prose-v1/r3/fast.jsonl":"d438e3581425db645992b9cf3ffdd8c455d0d7cde54bcd93f7a7543d38d6b34c",
    "ordinary_prose/answers.json":"4f0c588da48245fd31a32d88473d9871dc942b0d54ec89da0193a6c4f6f1a16a",
    "ordinary_prose/questions.json":"50f329d5b1f0ed0a692e0b38785c79f603c8339bea4d9a3d09e51f2e98fad24c",
    "gfusion/questions.json":"f18cd0aed9299fab10e9b61ac6529b78f2b049ec4cd2ea8f06ebf55dc6b3f1f0",
}


def check(flag,message):
    if not flag:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def data(work):
    raw = {}
    for fname,digest in HASHES.items():
        path = (work if fname.startswith(("edits-v1/","results/")) else ROOT)/fname
        buf = path.read_bytes()
        check(sha(buf)==digest,"unexpected source "+fname)
        raw[fname] = ([json.loads(line) for line in buf.splitlines()]
                      if fname.endswith(".jsonl") else json.loads(buf))
    rows = []
    for cohort,qfile,folder in (("R2-7","pilot","qwen7-prose-v1/qwen7"),
                                ("R3","r3","grounded-prose-v1/r3")):
        tasks = raw[f"edits-v1/r2/{qfile}.jsonl"]
        index = {x["source"]:j for j,x in enumerate(tasks)}
        for family in ("ar","fast"):
            for row in raw[f"results/{folder}/{family}.jsonl"]:
                if row["arm"] not in ("local","local8","local16"):
                    continue
                q = index[row["source"]]
                context = tasks[q]
                rows.append(dict(cohort=cohort,model=family,question=q,bits=row["bits"],
                                 value=row["payload"],key=row["key"],text=row["text"].rstrip(),
                                 task=dict(question=context["prompt"],answer=context["answer"],
                                           notes=context["support"])))
    for row in raw["ordinary_prose/answers.json"]:
        if row["arm"]=="plain":
            continue
        model,q = row["model"],row["question"]
        source = raw["gfusion/questions.json"]["questions"][q]
        prompt = raw["ordinary_prose/questions.json"][q] if model=="fast" else source["prompt"]
        check(sha(row["text"].encode())==row["sha256"],"R4 text corruption")
        rows.append(dict(cohort="R4",model="ar" if model=="ar4" else model,question=q,
                         bits=row["bits"],value=row["value"],key=row["key"],
                         text=row["text"].rstrip(),task=dict(question=prompt,criterion=source["criterion"])))
    expected = {(c,m,q,b) for c in ("R2-7","R3","R4") for m in ("ar","fast")
                for q in range(6) for b in (0,8,16)}
    rows.sort(key=lambda r:(r["cohort"],r["model"],r["question"],r["bits"]))
    check(len(rows)==108 and set((r["cohort"],r["model"],r["question"],r["bits"]) for r in rows)==expected,
          "incomplete cohorts")
    return rows


def endings(raw):
    result = []
    count = 0
    for end in boundaries(raw):
        if end<len(raw) and RU_SHORT.search(raw[:end]):
            continue
        count += 1
        if count>=4 and len(words(raw[:end]))>=100:
            result.append(end)
    return result


def pick(eligible,full,counts,passes):
    """Only 'early' can be implemented without first knowing the final answer."""
    stop = next((e for e in eligible if counts[e]>=125),full)
    last = eligible[-1] if eligible else full
    early = next((e for e in eligible if passes[e]),full)
    rescue = full
    if not passes[full]:
        rescue = next((e for e in reversed(eligible)
                       if 5*counts[e]>=4*counts[full] and passes[e]),full)
    return dict(full=full,last=last,first125=stop,rescue=rescue,early=early)


def decision(hit,alpha,pair):
    if not hit.detected or hit.p>alpha:
        return "absent"
    return "right" if (hit.bits,hit.value)==pair else "wrong"


def variants(raw,russian,reader):
    if russian:
        return [s for k,s in ru_edits(raw,reader) if k.startswith("forced_")]
    return [s for _,s in en_edits(raw,reader)]


def record(row,tool):
    raw = row["text"]
    pair = row["bits"],row["value"]
    russian = row["cohort"]=="R4" and row["model"]=="ar"
    eligible,full = endings(raw),len(raw)
    counts,passing,seen = {},{a:{} for a in LEVELS},{}
    for end in sorted(set(eligible+[full])):
        tic = time.process_time_ns()
        text = raw[:end]
        counts[end] = len(words(text))
        hit = tool.prose.detect(text,alpha=.01)
        audit = tool.audit(text) if decision(hit,.01,pair)=="right" else None
        if audit:
            check(audit.original.prose==hit,"sender and reader disagree")
        for a in LEVELS:
            passing[a][end] = bool(audit and audit.certifies(*pair,alpha=a,profile="S5"))
        seen[end] = dict(hit=hit,ms=(time.process_time_ns()-tic)/1.e6)
    edits = {}
    selections = {}
    for level in LEVELS:
        choices = pick(eligible,full,counts,passing[level])
        result = selections[str(level)] = {}
        for rule,end in choices.items():
            text = raw[:end]
            if end not in edits:
                changed = variants(text,russian,tool.prose.local)
                check(len(changed)==5,"wrong edit count")
                edits[end] = [tool.prose.detect(s,alpha=.01) for s in changed]
            forced = Counter(decision(h,level,pair) for h in edits[end])
            if rule=="early":
                positions = [e for e in seen if e<=end]
            elif rule=="rescue":
                positions = [full]
                if not passing[level][full]:
                    for e in reversed(eligible):
                        if e==full or 5*counts[e]<4*counts[full]:
                            continue
                        positions.append(e)
                        if passing[level][e]:
                            break
            else:
                positions = [end]
            result[rule] = dict(end=end,words=counts[end],removed=counts[full]-counts[end],
                                shortened=end!=full,certified=passing[level][end],
                                status=decision(seen[end]["hit"],level,pair),forced=forced,
                                checks=len(positions),warm_ms=sum(seen[e]["ms"] for e in positions))
        if result["rescue"]["shortened"]:
            check(result["rescue"]["certified"] and not result["full"]["certified"],
                  "unnecessary rescue")
    return dict(cohort=row["cohort"],model=row["model"],question=row["question"],bits=pair[0],
                sha=sha(raw.encode()),possible=sum(e<full for e in eligible),selections=selections)


def summarize(rows,level,rule):
    q = [r["selections"][level][rule] for r in rows]
    return dict(n=len(q),possible=sum(r["possible"]>0 for r in rows),
                outcomes=Counter(r["status"] for r in q),
                certified=sum(r["certified"] for r in q),
                shortened=sum(r["shortened"] for r in q),
                removed=sum(r["removed"] for r in q),
                forced=sum((Counter(r["forced"]) for r in q),Counter()),
                median_ms=statistics.median(r["warm_ms"] for r in q),
                total_checks=sum(r["checks"] for r in q))


def aggregate(rows):
    by = {"all":rows}
    for key in ("cohort","model","bits"):
        for value in sorted(set(r[key] for r in rows)):
            by[str(value)] = [r for r in rows if r[key]==value]
    return {str(a):{k:{rule:summarize(v,str(a),rule) for rule in RULES}
                    for k,v in by.items()} for a in LEVELS}


def pairs(rows,results):
    targets = set()
    for i,r in enumerate(results):
        for choices in r["selections"].values():
            for rule in ("rescue","early"):
                t = choices[rule]
                if t["shortened"]:
                    targets.add((i,t["end"]))
    rng = np.random.default_rng(SEED)
    mapping,packet = [],[]
    choices = sorted(targets)
    for k,j in enumerate(rng.permutation(len(choices))):
        i,end = choices[j]
        row = rows[i]
        full = row["text"]
        prefix = full[:end]
        x = int(rng.integers(2))
        a,b = (full,prefix) if x==0 else (prefix,full)
        mapping.append(dict(id=k,row=i,end=end,full=("A","B")[x]))
        packet.append(dict(id=k,task=row["task"],A=a,B=b))
    return mapping,packet


def run(work,tok,folder,out):
    rows = data(work)
    readers = {}
    vocab = vocabulary(tok)
    records = []
    for i,row in enumerate(rows):
        seed = row["key"]
        if seed not in readers:
            key = np.random.default_rng([8,seed]).bytes(32)
            readers[seed] = FastSenderCheck(ProsePayload(vocab,key))
            check(readers[seed].pinned,"unexpected tokenizer")
        records.append(record(row,readers[seed]))
        if i%18==17:
            print(i+1,flush=True)
    stats = aggregate(records)
    mapping,packet = pairs(rows,records)
    folder.mkdir(exist_ok=True,parents=True)
    raw = (json.dumps(packet,ensure_ascii=False,indent=2)+"\n").encode()
    (folder/"pairs.json").write_bytes(raw)
    (folder/"index.json").write_text(json.dumps(mapping,indent=2)+"\n")
    result = dict(seed=SEED,inputs=HASHES,summary=stats,n_pairs=len(packet),blind_sha=sha(raw),
                  records=records)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for a,d in stats.items():
        print(a,[(r,z["certified"],z["shortened"]) for r,z in d["all"].items()])
    print("pairs",len(packet),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","tok","folder","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
