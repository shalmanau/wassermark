"""S19. All rows, fixed reader. Do not rank or filter editor output."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

from wassermark.relation_payload import RelationGame, extract
from .screen import age, verdict
from .tasks import HERE, PROMPTS, cases, rows

LEVELS = (.001,.01)


def recover_question(graph):
    if not graph:
        return None
    ids = {i for i,k in graph[2] if k==0}
    if len(ids)!=1:
        return None
    idx = ids.pop()
    answer = []
    for j,col in enumerate(graph):
        if j==2:
            continue
        targets = {k for i,k in col if i==idx}
        if len(targets)!=1:
            return None
        answer.append(targets.pop())
    return answer


def intact(obs,n):
    if not obs:
        return False
    return all(len(col)==n and len({i for i,_ in col})==len({k for _,k in col})==n for col in obs)


def evaluate(versions):
    tasks = cases()
    reports = {}
    for version,variants in versions.items():
        assert sorted(variants)==list(range(len(tasks)))
        by_size = {}
        for n in (8,10):
            data,stats = [],Counter()
            counts,times = {},{"strict":[],"soft":[]}
            for ep in tasks:
                if ep["animals"]!=n:
                    continue
                route = variants[ep["id"]]
                text = route["text"]
                reader = RelationGame(ep["seed"])
                m,observed = extract(text)
                true = ep["graph"]
                overlap = [len(a&b) for a,b in zip(true,observed)]
                overlap += [0]*(len(true)-len(overlap))
                missing = [n-k for k in overlap]
                extra = [len(col)-k for col,k in zip(observed,overlap)]
                extra += [0]*(len(true)-len(extra))
                in_channel = m==n and all(a+b<=2 for a,b in zip(missing,extra))
                match_question = m==n and recover_question(observed)==recover_question(true)
                stats["seen"] += 1
                stats["truncated"] += int(route.get("capped",False))
                stats["profile_agrees"] += int(m==n)
                stats["targets"] += sum(map(len,true))
                stats["observed"] += sum(map(len,observed))
                stats["match"] += sum(overlap)
                stats["in_channel"] += int(in_channel)
                stats["solution_from_edges"] += int(match_question)
                for role,k in zip(("artist","city","music","frame"),overlap):
                    stats[f"match_{role}"] += k
                info = dict(id=ep["id"],m=m,missing=missing,extra=extra,in_channel=in_channel,
                            solution_match=match_question)
                for a in LEVELS:
                    for method in ("strict","soft"):
                        start = time.process_time_ns()
                        h = reader.decode(text,alpha=a,soft=method=="soft")
                        elapsed = (time.process_time_ns()-start)/1.e6
                        if a==.001:
                            times[method].append(elapsed)
                        status = verdict(h,ep["data"])
                        if in_channel:
                            assert status=="correct" and h.cost==0
                        k = f"{method}_{a}"
                        info[k] = dict(outcome=status,p=h.p,reason=h.reason,cost=h.cost,volume=h.volume)
                        counts.setdefault(k,Counter())[status] += 1
                        if method=="strict":
                            baseline = status if intact(observed,m) else "refused"
                            counts.setdefault(f"exact_{a}",Counter())[baseline] += 1
                data.append(info)
            by_size[n] = dict(stats=stats,
                               counts={k:{s:v[s] for s in ("correct","refused","wrong")}
                                       for k,v in counts.items()},
                               speed_ms={k:age(v) for k,v in times.items()},details=data)
            print(version,n,stats["match"],stats["targets"],stats["solution_from_edges"],
                  *(dict(counts[f"{k}_0.001"]) for k in ("exact","strict","soft")),flush=True)
        reports[version] = by_size
    return reports


def check_rows(path):
    raw = path.read_bytes()
    lines = [json.loads(s) for s in raw.decode().splitlines()]
    assert len({r["id"] for r in lines})==len(lines)
    return hashlib.sha256(raw).hexdigest(),{r["id"]:r for r in lines}


def main(source,src=None):
    fingerprints = {}
    if source=="mt":
        versions = {}
        for lang in ("ru","de"):
            digest,result = check_rows(HERE/f"mt_{lang}.jsonl")
            info = json.loads((HERE/f"mt_{lang}_run.json").read_text())
            assert info["sha256"]==digest
            versions[lang] = result
            fingerprints[lang] = digest
    else:
        folder = src or HERE
        config = json.loads((folder/"run.json").read_text())
        digest,inputs = check_rows(HERE/"gpu_input.jsonl")
        assert list(inputs.values())==rows()
        assert digest==config["data"]
        result_hash,result = check_rows(folder/"outputs.jsonl")
        assert sorted(result)==list(range(config["n"]))==list(range(len(inputs)))
        fingerprints = {"input":digest,"output":result_hash}
        versions = {k:{} for k in PROMPTS}
        for i,row in result.items():
            task,kind = divmod(i,len(PROMPTS))
            assert row["limit"]==inputs[i]["limit"]
            versions[list(PROMPTS)[kind]][task] = row
        if folder.resolve()!=HERE.resolve():
            for name in ("run.json","outputs.jsonl"):
                shutil.copyfile(folder/name,HERE/name)
    report = dict(digests=fingerprints,results=evaluate(versions))
    (HERE/f"{source}_evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=("mt","gpu"))
    p.add_argument("path",nargs="?",type=Path)
    args = p.parse_args()
    main(args.source,args.path)
