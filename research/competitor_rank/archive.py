"""Reproduce the full, unreselected R2-7/R3/R4 archive in the S22 studies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.competitor_rank.proxy import cache
from research.visible_race.stop import ROOT, check, data, sha, variants
from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary


def plain(work):
    # All source hashes are first checked by stop.data.
    for cohort,qfile,folder in (("R2-7","pilot","qwen7-prose-v1/qwen7"),
                                ("R3","r3","grounded-prose-v1/r3")):
        tasks = [json.loads(x) for x in (work/f"edits-v1/r2/{qfile}.jsonl").read_bytes().splitlines()]
        index = {x["source"]:j for j,x in enumerate(tasks)}
        for family in ("ar","fast"):
            for raw in (work/f"results/{folder}/{family}.jsonl").read_bytes().splitlines():
                r = json.loads(raw)
                if r["arm"]=="plain":
                    yield dict(cohort=cohort,model=family,question=index[r["source"]],bits=-1,
                               value=None,key=r["key"],text=r["text"].rstrip())
    for r in json.loads((ROOT/"ordinary_prose/answers.json").read_bytes()):
        if r["arm"]=="plain":
            yield dict(cohort="R4",model="ar" if r["model"]=="ar4" else r["model"],
                       question=r["question"],bits=-1,value=None,key=r["key"],text=r["text"].rstrip())


def original(work,mode):
    rows = data(work)
    if mode=="marker":
        return [r for r in rows if not r["bits"]]+list(plain(work))
    if mode=="payload":
        return [r for r in rows if r["bits"]]
    raise ValueError("unknown mode")


CONTROL = {
    "B5": ("paired-prose-v2/paired",
           "a990364e1d39b304619896c90f4ed743d26a11bbe716d2cf28bbd518de4d48a2",
           "1ec59e3138ea0f140179ddea713e5a02bfbb4e4aa220ab91d8a0519da4cf7f07"),
    "R2S": ("r2s-prose-v1/r2s",
            "1594f99e702b826535b816e9c9b2b4288b22eab741428e9e0c40eeb84ae72fbb",
            "1b5be6b725828422e516cc9bf15e677ee04a78de72e850d16cd477741f94c239"),
}


def transfer(work,mode):
    payload = mode=="payload"
    c = "R2S" if payload else "B5"
    folder = work/"results"
    name,*hashes = CONTROL[c]
    for model,digest in zip(("ar","fast"),hashes,strict=True):
        buf = (folder/name/(model+".jsonl")).read_bytes()
        check(sha(buf)==digest,"unexpected EN archive")
        for raw in buf.splitlines():
            r = json.loads(raw)
            arms = ("local8","local16") if payload else ("plain","local")
            if r["arm"] not in arms:
                continue
            b = r["bits"] if payload else (0 if r["arm"]=="local" else -1)
            yield dict(cohort=c,model=model,question=r["seed"]-(97700 if payload else 58000),
                       key=r["key"],bits=b,value=r.get("payload"),text=r["text"].rstrip(),ru=False)
    buf = [p.read_bytes() for p in sorted((folder/"gfusion-cross-v1/gfusion-cross").glob("[0-5]-*.json"))]
    check(len(buf)==48 and sha(b"".join(buf))==
          "5f6ab94d508d1e8338269328f1d14eb82f3fbc2a76b7157414f68589eca232a1","unexpected RU archive")
    for raw in buf:
        r = json.loads(raw)
        if r["arm"] not in (("8","16") if payload else ("plain","presence")):
            continue
        yield dict(cohort="D4d-"+r["profile"],model="gfusion",question=r["index"],
                   key=r["key"],bits=r["bits"] if r["arm"]!="plain" else -1,
                   value=r["payload"],text=r["text"].rstrip(),ru=True)


def derive(seed):
    return np.random.default_rng([8,seed]).bytes(32)


def records(tok,rows):
    used = set()
    for r in rows:
        local = LocalRace(tok,derive(r["key"]))
        ru = r.get("ru", r["cohort"]=="R4" and r["model"]=="ar")
        views = dict(clean=r["text"])
        if r["bits"]>=0:
            views["forced"] = variants(r["text"],ru,local)[0]
        n = len(local.ids(r["text"]))
        for view,text in views.items():
            tag = "-".join(map(str,(r["cohort"],r["model"],r["question"],r["bits"],view)))
            check(tag not in used,"duplicate tag")
            used.add(tag)
            ids = local.ids(text)
            if view=="forced":
                check(n!=len(ids),"forced edit failed to change number of tokens")
            yield dict(**{k:v for k,v in r.items() if k not in ("text","task","ru")},
                       ru=ru,text=text,view=view,tag=tag,ids=ids)


def fetch(work,folder,mode):
    model = work/"qwen/Qwen3-0.6B"
    tok = vocabulary(model/"tokenizer.json")
    rows = list(records(tok,transfer(work,"marker") if mode=="transfer" else original(work,mode)))
    check(len(rows)==(144 if mode=="payload" else 108),"missing records")
    cache(model,((r["tag"],r["ids"]) for r in rows),folder)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--mode",choices=("marker","payload","transfer"),default="marker")
    opt = p.parse_args()
    fetch(opt.work,opt.folder,opt.mode)
