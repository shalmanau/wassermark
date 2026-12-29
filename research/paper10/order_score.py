"""Fixed bilingual rule comparison, with all attempts counted."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from scipy.stats import binomtest
from . import audit,align_score,ordered,order_scan
from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA
from wassermark.minilm import MiniLM, ASSETS


def evaluate(reader,text,mode,encoder):
    task,r=ordered.detect(reader,text,mode=mode,alpha=audit.ALPHA,encoder=encoder)
    info=dict(transform=task.reason)
    if r is None:
        return dict(info,detected=False,p=1.)
    return dict(info,detected=bool(r.detected),p=float(r.p),channels=list(r.channels),
                bits=int(r.bits),hex=(int(r.value).to_bytes(r.bits//8,"big").hex()
                                      if r.bits else None))


def score(records,tokenizer,encoder):
    want={(i,case) for i in range(16) for case in order_scan.CASES}
    rows=[]
    durations=defaultdict(list)
    summary=defaultdict(lambda:{mode:Counter() for mode in ordered.MODES})
    used=None
    for r in records:
        i,case=r["i"],r["case"]
        want.remove((i,case))
        if r["models"]!=audit.OCR_HASH or r["dpi"]!=150:
            raise ValueError("Unexpected OCR model or resolution")
        task=order_scan.Sample(i,case)
        if used!=i:
            reader=CompleteExerciseReader(tokenizer,ExerciseKey.demo(task.seed))
            used=i
        for variant in ("typed","ocr","stripped"):
            kind="source" if variant=="typed" else "ocr"
            label=f"{case}_{variant}"
            row=dict(i=i,condition=label)
            for mode in ordered.MODES:
                if kind not in r:
                    info={"skip":r["skip"]}
                else:
                    raw=r[kind] if variant!="stripped" else ordered.PUNCT.sub(" ",r[kind])
                    text=" ".join(raw.split())
                    start=perf_counter()
                    try:
                        info=evaluate(reader,text,mode,encoder)
                    except (ArithmeticError,RuntimeError,ValueError) as err:
                        info={"skip":"detector_error","error":type(err).__name__}
                    durations[mode].append(perf_counter()-start)
                info["status"]=align_score.status(info,task,task.value.to_bytes(2,"big"))
                row[mode]=info
                summary[label][mode][info["status"]]+=1
            rows.append(row)
    if want or len(rows)!=192:
        raise ValueError("Incomplete paired evaluation")
    paired={}
    for alt in ("flex","minilm"):
        sub=[r for r in rows if r["condition"]=="partial_stripped"]
        pairs=Counter((r["order"]["status"]=="correct",r[alt]["status"]=="correct")
                      for r in sub)
        wins,losses=pairs[True,False],pairs[False,True]
        p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        paired[alt]=dict(n=len(sub),only_order=wins,only_alternative=losses,
                         exact_p=float(p),adjusted_p=min(1.,2.*p))
    for mode,times in durations.items():
        print(mode,len(times),"median(ms)",1000*median(times))
    return dict(summary=summary,paired=paired,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--encoder",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    tok=vocabulary(args.tokenizer)
    network=MiniLM(args.encoder)
    audit.write(args.out,dict(tokenizer=TOKENIZER_SHA,alpha=audit.ALPHA,
                              encoder=ASSETS,**score(json.loads(args.input.read_bytes()),tok,network)))
