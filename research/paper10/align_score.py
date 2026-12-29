"""One fixed lookup per method. Reference values enter only the outcome labels."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from scipy.stats import binomtest
from . import audit,align,align_scan,pair_scan
from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA


def evaluate(reader,text,mode):
    task,r=align.detect(reader,text,mode=mode,alpha=audit.ALPHA)
    info=dict(transform=task.reason)
    if r is None:
        return dict(info,detected=False,p=1.)
    return dict(info,detected=bool(r.detected),p=float(r.p),channels=list(r.channels),
                bits=int(r.bits),hex=(int(r.value).to_bytes(r.bits//8,"big").hex()
                                      if r.bits else None))


def status(info,sample,expected):
    if info.get("skip"):
        return info["skip"]
    if sample.case.startswith("negative"):
        return "false_positive" if info["detected"] else "negative"
    if sample.case=="conflict":
        return "unsafe" if info["detected"] else "refused"
    if not info["detected"]:
        return "miss"
    if info["bits"]!=len(expected)*8 or info["hex"]!=expected.hex():
        return "wrong"
    return "correct"


def score(records,tokenizer,*,legacy=False):
    if legacy:
        records=[r for r in records if r["page"]==2]
    cases=pair_scan.CASES if legacy else align_scan.CASES
    want={(i,case,dpi) for i in range(12) for case in cases for dpi in audit.DPI}
    rows=[]
    durations=defaultdict(list)
    summary=defaultdict(lambda:{mode:Counter() for mode in align.MODES})
    used=None
    for r in records:
        i,case,dpi=r["i"],r["case"],r["dpi"]
        want.remove((i,case,dpi))
        if r["models"]!=audit.OCR_HASH:
            raise ValueError("Unexpected OCR model")
        task=pair_scan.Sample(i,case) if legacy else align_scan.Sample(i,case)
        if used!=i:
            seed=task.lesson.seed if legacy else task.seed
            reader=CompleteExerciseReader(tokenizer,ExerciseKey.demo(seed))
            used=i
        for kind in (("ocr",) if dpi==audit.DPI[1] else ("ocr","source")):
            key=str(dpi) if kind=="ocr" else "typed"
            label=f"{case}_{key}"
            row=dict(i=i,condition=label)
            for mode in align.MODES:
                if kind not in r:
                    info={"skip":r["skip"]}
                else:
                    text=" ".join(r[kind].split())
                    start=perf_counter()
                    try:
                        info=evaluate(reader,text,mode)
                    except (ArithmeticError,RuntimeError,ValueError) as err:
                        info={"skip":"detector_error","error":type(err).__name__}
                    durations[mode].append(perf_counter()-start)
                expected=task.lesson.expected(2) if legacy else task.value.to_bytes(2,"big")
                info["status"]=status(info,task,expected)
                row[mode]=info
                summary[label][mode][info["status"]]+=1
            rows.append(row)
    if want or len(rows)!=180 or len(summary)!=15:
        raise ValueError("Incomplete paired evaluation")
    paired={}
    if not legacy:
        for dpi in audit.DPI:
            sub=[r for r in rows if r["condition"]==f"distractor_{dpi}"]
            pairs=Counter((r["align"]["status"]=="correct",r["single"]["status"]=="correct")
                          for r in sub)
            wins,losses=pairs[True,False],pairs[False,True]
            p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            paired[str(dpi)]=dict(n=len(sub),only_align=wins,only_single=losses,
                                  exact_p=float(p),adjusted_p=min(1.,2.*p))
    for mode,times in durations.items():
        print("orders" if legacy else "grammar",mode,len(times),"median(ms)",1000*median(times))
    return dict(summary=summary,paired=paired,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--orders",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    tok=vocabulary(args.tokenizer)
    results=score(json.loads(args.input.read_bytes()),tok)
    legacy=score(json.loads(args.orders.read_bytes()),tok,legacy=True)
    audit.write(args.out,dict(tokenizer=TOKENIZER_SHA,alpha=audit.ALPHA,
                              grammar=results,orders=legacy))
