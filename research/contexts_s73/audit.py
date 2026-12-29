"""Verify S73 artifacts and prepare two independent shuffled reviews, 36 responses per pair."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from research.trace_s49.audit import require,tokenizer,digest,BASE,SPECS,MODELS
from research.trace_s49.cpu import save
from research.live_trial_s55.evaluate import read,review,score
from research.live_trial_s55.generate import secret
from research.grounded_s60.audit import verify_row,GUIDE
from research.word_boundary.score import variations
from research.word_pivots.controls import KEYS, HALF, calibrated
from research.refine_s68.adapter import Reader,load_common
from research.refine_s68.first import Reader as First
from wassermark.lexical_pivot import Lexicon
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .items import HERE,QUESTIONS,ARMS,jobs

FROZEN="053ef7f"
GROUPS={"ar4":("ar4",),"paired":("ar","fast")}
LEVELS=read(HERE.parent/"refine_s68/levels.json")


def source(folder,profile):
    spec=read(HERE/(profile+".json"))
    manifest=read(folder/"source_manifest.json")
    data="questions.jsonl"
    require(set(manifest)=={spec["entry"],*spec["files"],data},"unexpected source set")
    for path,expected in manifest.items():
        name="research/contexts_s73/"+data if path==data else path
        raw=(BASE/name).read_bytes()
        if digest(raw)!=expected:
            raw=subprocess.check_output(["git","show",FROZEN+":"+name],cwd=BASE)
        require(digest(raw)==expected,"source differs "+path)
    require(manifest[data]==spec["args"][3],"payload mismatch")
    raw=[json.loads(line) for line in (HERE/data).read_bytes().splitlines()]
    require(raw==list(jobs()),"jobs differ")
    return manifest[data],raw


def packets(folder,models,profile):
    expected,tasks=source(folder,profile)
    meta=read(folder/"run.json")
    paired=profile=="paired"
    require(meta["experiment"]=="S73-"+profile and meta["data"]==expected,"incorrect profile or prompt file")
    limit=320 if paired else 482
    require(meta["limit"]==limit and meta["transformers"]=="4.57.6" and
            meta.get("temp",meta.get("temperature"))==.75 and meta.get("top",meta.get("k"))==64,
            "policy mismatch")
    if paired:
        require(meta['threshold']==.90 and meta['subblock']==8 and set(GROUPS[profile])==set(meta['models']),"Fast settings")
        tasks=[r for r in tasks if r["lang"]=="en"]
    files=[folder/"run.json",folder/"source_manifest.json"]
    table={}
    for family in GROUPS[profile]:
        native=tokenizer(models,family)
        details=meta["models"][family] if paired else meta
        require(details["revision"]==SPECS[MODELS[family]]["revision"],"wrong model revision")
        path=folder/(family+".jsonl")
        files.append(path)
        rows=[json.loads(s) for s in path.read_bytes().splitlines()]
        require(len(tasks)==len(rows)==details["n"],"incomplete output")
        if paired:
            require(details['forwards']==sum(r['forwards'] for r in rows),"forward counter mismatch")
        else:
            require(meta["batch"]==6 and len(meta["batches"])==18,"unexpected batch")
            for i,chunk in enumerate(meta["batches"]):
                require(chunk["start"]==6*i and sum(r["tokens"] for r in rows[i*6:i*6+6])==chunk["tokens"],"batch lengths")
        for job,row in zip(tasks,rows,strict=True):
            tag=family+"-"+job["source"]+"-"+job['arm']
            verify_row(native,job,row,family,limit)
            require(tag not in table,"duplicate row")
            table[tag]=(tag,job,row)
    require(len(table)==108,"bad item count")
    return list(table.values()),{p.name:digest(p.read_bytes()) for p in files}


def masked(rows,number):
    for tag,job,row in rows:
        k=job["id"]-1
        if k//3==number:
            question=QUESTIONS[k][1 if job["lang"]=="en" else 2]
            yield tag,dict(prompt=question+"\n\nСведения для проверки. "+QUESTIONS[k][3]),row


def packet_key(profile,number):
    return "s73_"+profile+"_"+str(number+1)


def panels(rows,profile,ratings,join):
    quality={str(i):dict(rows={}) for i in (1,2)}
    for number in range(3):
        data=list(masked(rows,number))
        key=packet_key(profile,number)
        require(len(data)==36,"incomplete review block")
        review(data,ratings,key,join=join,target=ratings,extra=GUIDE)
        for i in (1,2):
            path=ratings/key/str(i)/"RULES.md"
            if not join:
                path.write_text(path.read_text().replace("S60 ·","S73 ·"))
            else:
                q=read(ratings/("quality_"+key+".json"))[str(i)]["rows"]
                require(set(q)=={r[0] for r in data},"rating row mismatch")
                quality[str(i)]["rows"].update(q)
    if join:
        for v in quality.values():
            require(len(v["rows"])==len(rows),"overlapping reviews")
        save(HERE/("quality_"+profile+".json"),quality)


def attempt(reader,text,lang):
    parts=variations(text,lang)
    t=process_time()
    clean=reader.detect(text)
    elapsed=process_time()-t
    t=process_time()
    cert=reader.certify(text)
    spent=process_time()-t
    values={k:reader.detect(v) for k,v in parts.items()}
    require(values["clean"]==values["retype"]==clean==cert.clean,"retyping changed detection")
    for a,b in (("replace","substitution"),("insert","insertion"),("delete","deletion")):
        require(values[a]<=getattr(cert,b)<=cert.worst,"certificate failed")
    values.update(worst=cert.worst)
    return dict(values=values,certificate=asdict(cert),read_ms=elapsed*1000,check_ms=spent*1000)


def thresholds(lang,j,arm):
    mode="H" if arm=="pivot" else arm
    return LEVELS[lang][mode][str(j["key"])]


def calibration(lang):
    """S68 uses the second quarter. The first quarter determined frequent groups."""
    half=HALF[lang]
    with np.load(HERE.parent/"word_pivots"/(lang+"_controls.npz")) as controls:
        return {key:[arr[half//2:half,1,i] for arr in controls.values()]
                for i,key in enumerate(KEYS[lang])}


def scoring(rows,models,tok_path):
    result={}
    lex=Lexicon(vocabulary(tok_path))
    for family,lang in sorted({(r["model"],j["lang"]) for _,j,r in rows}):
        scope=[row for row in rows if row[2]["model"]==family and row[1]["lang"]==lang]
        other=[r for r in scope if r[1]["arm"]!="split"]
        result.update(score(other,models,tok_path,native=tokenizer(models,family)))
        common=load_common(lang)
        references=calibration(lang)
        for tag,j,r in scope:
            text=r["text"]
            arm=j["arm"]
            if arm=="split":
                result[tag]=dict(nwords=len(words(text)),measures={})
            s=result[tag]["measures"]
            if arm in ("plain","split"):
                for name,cls in (("split",Reader),("first",First)):
                    s[name]=attempt(cls(lex,secret(j["key"]),common),text,lang)
            for name in set(s)&{"pivot","split","first"}:
                entry=s[name]
                levels=thresholds(lang,j,name)
                if name=="pivot":
                    # The S55 score() helper uses a half. Replace it with the S68 calibration set.
                    entry["calibrated"]={k:float(calibrated(p,references[j["key"]]))
                                         for k,p in entry["values"].items()}
                    for a,cut in levels.items():
                        for k,p in entry["values"].items():
                            require((p<=cut)==(entry["calibrated"][k]<=float(a)),"cut and rank disagree")
                entry["thresholds"]=levels
            expected={"plain":set(ARMS[1:])|{"first"},"split":{"split","first"}}.get(arm,{arm})
            require(set(s)==expected,"missing score")
    return result


def run(folder,models,tok_path,profile,ratings,stage):
    rows,files=packets(folder,models,profile)
    path=HERE/("audit_"+profile+".json")
    if stage=="blind":
        save(path,files)
        panels(rows,profile,ratings,False)
    else:
        require(read(path)==files,"artifact changed")
        if stage=="grades":
            panels(rows,profile,ratings,True)
        elif stage=="score":
            save(HERE/("scores_"+profile+".json"),scoring(rows,models,tok_path))
        else:
            raise ValueError("unknown audit stage")
    print("S73",profile,stage,len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("models",type=Path)
    cli.add_argument("tok_path",type=Path)
    cli.add_argument("profile",choices=GROUPS)
    cli.add_argument("ratings",type=Path)
    cli.add_argument("stage",choices=("blind","score","grades"))
    run(**vars(cli.parse_args()))
