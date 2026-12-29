"""Build the two-letter checks for Qwen. No original prompts or payloads."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .drafts import HERE,fingerprint,load,dump
from .internal import compact,material
from .judge import lexical


CONTROLS = [
    ("The club will [begin] the meeting at noon.","start","cancel"),
    ("Mia found a [large] box on the shelf.","big","tiny"),
    ("We [purchased] two tickets on Monday.","bought","sold"),
    ("We need to [repair] the radio today.","fix","sell"),
    ("The [final] attempt succeeded.","last","first"),
    ("We need [additional] paper for the task.","extra","less"),
    ("We [located] the missing ticket.","found","destroyed"),
    ("She [closed] the window before leaving.","shut","opened"),
]


def entries(docs):
    rows = []
    for doc in docs:
        for i,s in enumerate(doc["slots"]):
            before = s["body"]
            for j,opt in enumerate(s.get("choices",s.get("eligible",[]))):
                if len(opt["edits"])!=1:
                    continue
                new = opt["body"]
                if not lexical(s,dict(complete=True,text=new))[0]:
                    continue
                a = opt["edits"][0]
                u,v = a["start"],a["stop"]
                tail = before[v:]+s["terminator"]
                template = before[:u]+"[{}]"+tail
                assert before[:u]+a["replacement"]+before[v:]==new
                rows.append(dict(id=len(rows),doc=doc["id"],slot=i,
                                 idx=opt.get("sample",j),original=template.replace("{}",before[u:v],1),
                                 proposed=template.replace("{}",a["replacement"],1)))
    return rows


def blind(rows,folder):
    rng = np.random.default_rng(624302)
    folder.mkdir(exist_ok=True,parents=True)
    chosen = []
    for i in sorted({r["doc"] for r in rows}):
        options = [r for r in rows if r["doc"]==i]
        if len(options)<6:
            raise ValueError("insufficient singles")
        indices = np.random.default_rng([624301,i]).permutation(len(options))
        chosen.extend(options[j] for j in indices[:6])
    rng.shuffle(chosen)
    audit = [dict(id=i,original=r["original"],proposed=r["proposed"])
             for i,r in enumerate(chosen)]
    dump(folder/"pairs.json",audit)
    dump(folder.parent/(folder.name+"-link.json"),[r["id"] for r in chosen])


def prepare(docs,stage,blind_folder=None):
    rows = entries(docs)
    if blind_folder:
        blind(rows,blind_folder)
    for s,good,bad in CONTROLS:
        for expected,word in ((True,good),(False,bad)):
            rows.append(dict(id=len(rows),control=expected,original=s,
                             proposed=s[:s.index("[")+1]+word+s[s.index("]"):]))
    file = HERE/f"teacher_{stage}.jsonl"
    compact(file,rows)
    config = load(HERE/"gpu.json")
    config.update(entry="research/auto_rewrite/teacher_gpu.py",
                  args=["/kaggle/temp/wassermark/substitutions.jsonl",
                        "/kaggle/temp/models","/kaggle/working/auto-teacher",fingerprint(file)])
    dump(HERE/f"teacher_{stage}.json",config)
    print(len(rows),fingerprint(file))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("stage",choices=("internal","external"))
    p.add_argument("--blind_folder",type=Path)
    args = p.parse_args()
    prepare(material(args.input),args.stage,args.blind_folder)
