"""Reconcile blinded endings without exposing users' generated text in the report."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from research.visible_race.stop import LEVELS, check, data, pairs, sha

EXPECTED = "e5f0d77055a0f8e111bad3e8f60e2f2587fa2fbe074de81eafbb59d589510b32"
JUDGES = ("methods","semantic","coordinator")


def prepare(work,source,folder):
    result = json.loads(source.read_bytes())
    mapping,packet = pairs(data(work),result["records"])
    output = (json.dumps(packet,ensure_ascii=False,indent=2)+"\n").encode()
    check(sha(output)==result["blind_sha"]==EXPECTED,"unexpected pair archive")
    check(len(mapping)==len(packet)==35,"wrong number of pairs")
    return result,mapping,packet


def split(folder,packet):
    for i in range(len(JUDGES)):
        dest = folder/f"part{i+1}"
        dest.mkdir(exist_ok=True,parents=True)
        (dest/"pairs.json").write_text(json.dumps(packet[i::3],ensure_ascii=False,indent=2)+"\n")
        (dest/"RUBRIC.md").write_bytes(Path(__file__).with_name("STOP_BLIND.md").read_bytes())


def audit(source,output,rows):
    for g in rows:
        check(isinstance(g["retained"],int) and g["retained"] in (0,1),"retention field")
        check(all(len(g[x])==3 and set(g[x])<=set("01") for x in ("full","short")),"rubric field")
    lookup = {(g["row"],g["end"]):g for g in rows}
    check(len(lookup)==len(rows)==35,"duplicate rating")
    report = {}
    stats = source["summary"]
    for alpha in map(str,LEVELS):
        level = report[alpha] = {}
        for rule in ("rescue","early"):
            rated = []
            for i,r in enumerate(source["records"]):
                v = r["selections"][alpha]
                sel = v[rule]
                if not sel["shortened"]:
                    continue
                grade = lookup[i,sel["end"]]
                check(sel["certified"],"shortened without certificate")
                rated.append((r,grade,not v["full"]["certified"]))
            add = [(r,g) for r,g,new in rated if new]
            check(len(add)==stats[alpha]["all"][rule]["certified"]-
                  stats[alpha]["all"]["full"]["certified"],"not monotone")
            level[rule] = dict(changed=len(rated),full_ok=sum(g["full"]=="111" for _,g,_ in rated),
               shortened_ok=sum(g["short"]=="111" for _,g,_ in rated),
               retained=sum(g["retained"] for _,g,_ in rated),
               retained_and_ok=sum(g["short"]=="111" and g["retained"] for _,g,_ in rated),
               recovered=len(add),recovered_models=Counter(r["model"] for r,g in add),
               recovered_and_ok=sum(g["short"]=="111" and g["retained"] for _,g in add),
               lost_facts=sum(g["full"][0]=="1" and g["short"][0]=="0" for _,g,_ in rated),
               lost_complete=sum(g["full"][1]=="1" and g["short"][1]=="0" for _,g,_ in rated),
               changed_ids=[g["id"] for _,g,_ in rated])
    primary = report["0.01"]["rescue"]
    no_wrong = all(r["selections"]["0.01"]["rescue"]["status"]!="wrong" or
                   r["selections"]["0.01"]["full"]["status"]=="wrong" for r in source["records"])
    passed = primary["recovered"]>=6 and primary["recovered_and_ok"]>=3 and no_wrong and (
             set(primary["recovered_models"])=={"ar","fast"})
    output.update(summary=report,n=len(rows),retained=sum(g["retained"] for g in rows),
                  retained_and_ok=sum(g["retained"] and g["short"]=="111" for g in rows),
                  no_new_wrong=no_wrong,qualified=passed,grades=sorted(rows,key=lambda g:g["id"]))


def run(work,source,folder,output,*,prepare_only=False):
    result,mapping,packet = prepare(work,source,folder)
    if prepare_only:
        split(folder,packet)
        return
    reviewed = dict(packets=EXPECTED,source=sha(source.read_bytes()),judges={})
    grades = []
    for i,judge in enumerate(JUDGES):
        dest = folder/f"part{i+1}"
        check(json.loads((dest/"pairs.json").read_bytes())==packet[i::3],"packet changed")
        check((dest/"RUBRIC.md").read_bytes()==Path(__file__).with_name("STOP_BLIND.md").read_bytes(),
              "rubric changed")
        raw = (dest/"grades.json").read_bytes()
        reviewed["judges"][judge] = sha(raw)
        for grade,m in zip(json.loads(raw),mapping[i::3],strict=True):
            check(grade["id"]==m["id"] and grade["note"].strip(),"wrong id")
            full = m["full"]
            short = "B" if full=="A" else "A"
            grades.append(dict(id=m["id"],row=m["row"],end=m["end"],judge=judge,
                               full=grade[full],short=grade[short],retained=grade["retained"]))
    audit(result,reviewed,grades)
    output.write_text(json.dumps(reviewed,indent=2,allow_nan=False)+"\n")
    for a,d in reviewed["summary"].items():
        print(a,[(r,z["changed"],z["retained"],z["retained_and_ok"],z["recovered_and_ok"])
                 for r,z in d.items()])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","source","folder","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--prepare-only",action="store_true")
    run(**vars(p.parse_args()))
