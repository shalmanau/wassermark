"""R10c paper protocol. Generate fresh pixel-only transcripts or replay them verbatim."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil, floor
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np

from wassermark.entities import normalize
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA
from . import sheet

DIGEST="d231aba6147a3caed3812d136a933f673705127aea839a06df52b546fe45aa12"
OCR_HASH={
    "rus":"e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225",
    "eng":"7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
}
MODEL={"ru":"rus","en":"eng","full":"rus+eng"}
DPI=(150,300)
ALPHA=.001
EDITS={
    (1,"ru"):("л[её]гкую","тяжёлую"),
    (1,"en"):("lightweight","heavy"),
    (2,"ru"):("Сергей","Андрей"),
    (2,"en"):("Sergey","Andrew"),
}
COUNTS=dict(demo=8,edited=8,typed=4,typed_edited=4,full=4,control=8,holdout=96)


def study():
    yield "demo", sheet.DEMO
    yield "control", sheet.Lesson(sheet.SEED,sheet.VALUE,sheet.WORD,negative=True)
    for i in range(len(sheet.EXTRA)):
        yield f"h{i:02d}",sheet.extra(i)


def digest(raw):
    return sha256(raw).hexdigest()


def write(path,data):
    raw=(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=raw:
        raise FileExistsError(f"Different content at {path}, use a new --out")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    print(path,digest(raw),flush=True)


def check_models(models):
    for name,expected in OCR_HASH.items():
        if digest((models/f"{name}.traineddata").read_bytes())!=expected:
            raise ValueError(f"{name} must be the pinned tessdata_fast 4.1.0 file")


def raster(pdf,page,dpi):
    """Strip the container and throw away the PGM header, keeping only pixels."""
    raw=subprocess.check_output(
        ["pdftoppm","-f",str(page),"-l",str(page),"-r",str(dpi),"-gray","-singlefile","-"],
        input=pdf)
    header=re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\n",raw)
    if header is None:
        raise ValueError("Expected a grayscale PGM")
    w,h=map(int,header.groups())
    return np.frombuffer(raw,dtype=np.uint8,offset=header.end()).reshape(h,w)


def window(img,page,lang,dpi):
    if lang=="full":
        return img
    x,y,end,bottom=sheet.REGIONS[page,lang]
    i=sheet.INSET
    unit=dpi/72
    return img[ceil((y+i)*unit):floor((bottom-i)*unit),
               ceil((x+i)*unit):floor((end-i)*unit)]


def recognize(img,dpi,model,models):
    """No file name, page number, previous result, text layer, or tag goes to OCR."""
    h,w=img.shape
    pgm=f"P5\n{w} {h}\n255\n".encode()+img.tobytes()
    env=dict(os.environ,OMP_NUM_THREADS="1",OMP_THREAD_LIMIT="1")
    return subprocess.check_output(
        ["tesseract","stdin","stdout","--tessdata-dir",str(models),"-l",model,
         "--psm","6","--dpi",str(dpi)],env=env,input=pgm).decode("utf-8")


def edits(text,page,lang):
    pattern,replacement=EDITS[page,lang]
    result,n=re.subn(r"\b"+pattern+r"\b",replacement,text,flags=re.IGNORECASE)
    return result if n==1 else None


def words(s):
    return re.findall(r"[^\W\d_]+",normalize(s))


def distance(a,b):
    # Levenshtein over word sequences, unit insertion, deletion and replacement.
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+int(x!=y)))
        prev=row
    return prev[-1]


def timer(timing,group,f,*args,**kw):
    before=perf_counter()
    try:
        return f(*args,**kw)
    finally:
        timing[group].append(perf_counter()-before)


def scan(models,timing):
    check_models(models)
    pages={}
    for label,lesson in study():
        print(f"Raster {label}",flush=True)
        pdf,body,visible=sheet.document(lesson,allow_empty=True)
        if label=="demo" and (digest(pdf)!=DIGEST or pdf!=sheet.OUTPUT.read_bytes()):
            raise ValueError("The study PDF and frozen printout differ")
        doc=pages[label]=dict(pdf=digest(pdf),trials={})
        for page in (1,2):
            for dpi in DPI:
                img=timer(timing,f"render_{dpi}",raster,pdf,page,dpi)
                for lang in (("ru","en","full") if label=="demo" else sheet.LANG):
                    rid=f"{page}_{lang}_{dpi}"
                    source=visible[page] if lang=="full" else body[page,lang]
                    trial=doc["trials"][rid]=dict(source=source)
                    if source is None:
                        trial["skip"]="no_passage"
                        continue
                    crop=window(img,page,lang,dpi)
                    trial["shape"]=list(crop.shape)
                    trial["pixels"]=digest(crop.tobytes())
                    kind="page" if lang=="full" else "crop"
                    try:
                        trial["ocr"]=timer(timing,f"{kind}_{dpi}",recognize,crop,dpi,
                                           MODEL[lang],models)
                    except (subprocess.CalledProcessError,UnicodeDecodeError) as err:
                        trial["skip"]=type(err).__name__
    return dict(models=OCR_HASH,documents=pages)


def read(reader,text):
    """Only the public threshold, a key, a vocabulary and the uncorrected text."""
    result=reader.detect(text,alpha=ALPHA)
    return dict(detected=bool(result.detected),bits=int(result.bits),
                hex=(int(result.value).to_bytes(result.bits//8,"big").hex()
                     if result.bits else None),
                p=float(result.p),channels=list(result.channels),reason=result.reason)


def assess(reader,expected,ref,raw,record,timing):
    if raw is None:
        return dict(record,status=record.get("failure","no_passage"))
    text=" ".join(raw.split())
    a,b=words(ref),words(text)
    record.update(words=len(a),after=len(b),distance=distance(a,b))
    try:
        result=timer(timing,"detector",read,reader,text)
    except (ValueError,ArithmeticError,RuntimeError) as exc:
        return dict(record,status="detector_error",exception=type(exc).__name__)
    if not result["detected"]:
        status="negative" if expected is None else "miss"
    elif expected is None:
        status="false_positive"
    elif result["bits"]==8*len(expected) and result["hex"]==expected.hex():
        status="correct"
    else:
        status="wrong"
    return dict(record,**result,status=status)


def score(data,tok,timing):
    if data["models"]!=OCR_HASH or data["documents"]["demo"]["pdf"]!=DIGEST:
        raise ValueError("Transcript is not from the specified experiment")
    rows=[]
    for label,lesson in study():
        trials=data["documents"][label]["trials"]
        reader=CompleteExerciseReader(tok,ExerciseKey.demo(lesson.seed))
        for rid,trial in trials.items():
            first,lang,last=rid.split("_")
            page,dpi=int(first),int(last)
            target=lesson.expected(page)
            source,raw=trial["source"],trial.get("ocr")
            group=label if label in ("demo","control") else "holdout"
            if lang=="full":
                group="full"
            base=dict(label=label,page=page,lang=lang,dpi=dpi,
                      expected=target.hex() if target is not None else None)
            if raw is None:
                base["failure"]=trial["skip"]
            rows.append(assess(reader,target,source,raw,dict(base,group=group),timing))
            if group!="demo":
                continue
            modified=edits(source,page,lang)
            if modified is None:
                raise ValueError("The planned word does not occur once in the typeset passage")
            altered=None if raw is None else edits(" ".join(raw.split()),page,lang)
            row=dict(base,group="edited")
            if raw is not None and altered is None:
                row["failure"]="edit_unavailable"
            rows.append(assess(reader,target,modified,altered,row,timing))
            if dpi==DPI[0]:
                for direct,what in ((source,"typed"),(modified,"typed_edited")):
                    row=dict(base,group=what,dpi=None)
                    rows.append(assess(reader,target,direct,direct,row,timing))
    if Counter(r["group"] for r in rows)!=COUNTS:
        raise ValueError("Trials missing or duplicated")
    summary={group:dict(Counter(r["status"] for r in rows if r["group"]==group))
             for group in COUNTS}
    details={}
    for page,lang in sheet.REGIONS:
        for dpi in DPI:
            subset=[r for r in rows if r["group"]=="holdout" and
                    (r["page"],r["lang"],r["dpi"])==(page,lang,dpi)]
            if len({r["label"] for r in subset})!=12 or len(subset)!=12:
                raise ValueError("Holdout mismatch")
            details[f"{page}_{lang}_{dpi}"]=dict(Counter(r["status"] for r in subset))
    print(summary,details,flush=True)
    return dict(tokenizer=TOKENIZER_SHA,alpha=ALPHA,summary=summary,
                holdout_by_condition=details,rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--models",type=Path,help="Directory containing rus and eng traineddata")
    source.add_argument("--replay",type=Path,help="Use an already saved transcripts.json")
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    timing=defaultdict(list)
    tok=vocabulary(args.tokenizer)
    if args.replay:
        data=json.loads(args.replay.read_bytes())
    else:
        data=scan(args.models,timing)
        write(args.out/"transcripts.json",data)
    write(args.out/"audit.json",score(data,tok,timing))
    for name,times in sorted(timing.items()):
        avg,median,p95=np.mean(times)*1000,np.median(times)*1000,np.quantile(times,.95)*1000
        print(f"{name} n={len(times)} mean={avg:.3f} median={median:.3f} p95={p95:.3f} ms")


if __name__=="__main__":
    main()
