"""Primary and diagnostic S12 assignments, lexical changes, text-only reading."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from research.rewriting.editorial import render
from research.sentence_sync.pilot import alterations
from wassermark.sentence_bytes import _bytes
from .common import FOLDER, NAMES, PROFILES, SEEDS, cpu, dump, key, random_cases, reader, source, times


def cases():
    yield "marker",None,None
    for bits in (8,16,32,64):
        for label,x in (("zero",0),("max",(1 << bits)-1)):
            yield f"{label}_{bits}",x,bits
    yield "internal_32",0x1234ABCD,32
    yield "internal_64",0x123456789ABCDEF0,64
    for text in ("A","OK","м!","НПК","NPK!","да","🔬","water","science","парк","Water123"):
        yield text,text,None
    for h in ("00414200","0000414243440000"):
        yield h,bytes.fromhex(h),None


def validate(p):
    for value,bits in [
        ("наука",None), ("",None), (b"",None), (1,24), (1,40), (1<<64,64), (-1,8),
    ]:
        try:
            p.encode(value,bits=bits)
        except ValueError:
            continue
        raise AssertionError("an invalid message was accepted")


def check(out,rows,alt,name,truth,r,events):
    before = render(rows,out)
    insert = ("This point often raises questions." if name in ("faraday","noise")
              else "Об этом часто спрашивают дети.")
    for label,lines in alterations(before,alt,insert):
        if label not in ("clean","replace","all") and not (r.sync and label in ("added","lost")):
            continue
        text = " ".join(lines)
        h,us = cpu(r.decode,text)
        correct = h.detected and h.data == truth
        item = events[label]
        item["cpu"].append(us)
        item["counts"]["correct" if correct else "wrong" if h.detected else h.reason] += 1
        if label != "all" and not correct:
            raise AssertionError((label,h,truth))


def series(name,profile,alpha,seed,*,codec=None,extra=()):
    rows,alt = source(name)
    n = len(rows)
    if codec is None:
        r,init_us = cpu(reader,profile,key(seed),alpha)
    else:
        r,init_us = cpu(codec,profile,key(seed))
    p,prepare_us = cpu(r.prepare,rows)
    validate(p)
    events = defaultdict(lambda:dict(counts=Counter(),cpu=[]))
    rows_by_task = {}
    for task,items in (
        ("primary",(*cases(),*extra)),
        ("random_32",((f"v_{i}",x,32) for i,x in enumerate(random_cases(n,32,seed)))),
        ("random_64",((f"v_{i}",x,64) for i,x in enumerate(random_cases(n,64,seed)))),
    ):
        timing,stats,details = [],Counter(),[]
        costs,changes,attempts = [],[],[]
        for label,value,bits in items:
            data = _bytes(value,bits)
            width = r.center(value,bits)[1]
            out,us = cpu(p.encode,value,bits=bits)
            timing.append(us)
            detail = dict(id=label,data=data.hex())
            if not out:
                if width > r.rank_limit(n):
                    reason = "rank"
                elif p.solve(value,bits=bits) is None:
                    reason = "unreachable"
                elif r.sync:
                    reason = "uncertified"
                else:
                    raise AssertionError("unexplained refusal")
                stats[reason] += 1
                detail["status"] = reason
            else:
                assert r.sync == out.certified
                h = r.decode(out.text)
                assert h.detected and h.data == data and h.bits == 8*len(data)
                if hasattr(h,"family"):
                    assert h.family == r._state(data,value) & r.family_mask
                    detail.update(family=h.family,index_bits=h.index_bits)
                if isinstance(value,str):
                    assert h.utf8 == value
                if task == "primary":
                    check(out,rows,alt,name,data,r,events)
                stats["ok"] += 1
                stats["first"] += int(out.attempts == 1)
                changes.append(len(out.changed))
                costs.append(out.cost)
                attempts.append(out.attempts)
                detail.update(status="ok",changed=len(out.changed),attempts=out.attempts,
                              cost=out.cost,sha256=sha256(out.text.encode()).hexdigest())
            details.append(detail)
        rows_by_task[task] = dict(n=len(timing),stats=stats,writer=times(timing),details=details,
                                  changes=sum(changes),cost=sum(costs),attempts=sum(attempts))
    summary = {k:dict(stats=v["counts"],read=times(v["cpu"])) for k,v in events.items()}
    return dict(n=n,init_us=init_us,prepare_us=prepare_us,events=summary,**rows_by_task)


def main():
    report = {}
    for alpha in (.001,.01):
        for profile in PROFILES:
            block = report[f"{profile}-{alpha}"] = {}
            for name in NAMES:
                entries = block[name] = {seed:series(name,profile,alpha,seed) for seed in SEEDS}
                rows = {}
                for task in ("primary","random_32","random_64"):
                    rows[task] = dict(sum((e[task]["stats"] for e in entries.values()),Counter()))
                print(alpha,profile,name,json.dumps(rows),flush=True)
    records,summary = {},{}
    for k,materials in report.items():
        records[k] = {}
        for name,entries in materials.items():
            records[k][name] = {seed:{t:e[t].pop("details")
                                     for t in ("primary","random_32","random_64")}
                                for seed,e in entries.items()}
        summary[k] = materials
    dump(FOLDER/"pilot.json",summary)
    # One short line per material and seed. Include the output digest for auditability.
    with (FOLDER/"cases.jsonl").open("w") as stream:
        for k,materials in records.items():
            for name,entries in materials.items():
                for seed,rows in entries.items():
                    line = dict(profile=k,material=name,seed=seed,**rows)
                    stream.write(json.dumps(line,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
