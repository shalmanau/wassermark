"""Score the fixed public preprocessing rules on the exact same raw strings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from scipy.stats import binomtest

from . import audit, pair
from .pair_scan import CASES, Sample, WORDS
from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA


def evaluate(reader,text,mode):
    """No reference page, number of rows or payload. No fallback after an answer."""
    task,r=pair.detect(reader,text,mode=mode,alpha=audit.ALPHA)
    info=dict(transform=task.reason)
    if mode!="raw":
        info.update(before=task.original,after=task.retained)
    if r is None:
        return dict(info,detected=False,p=1.)
    return dict(info,detected=bool(r.detected),p=float(r.p),channels=list(r.channels),
                bits=int(r.bits),hex=(int(r.value).to_bytes(r.bits//8,"big").hex()
                                      if r.bits else None))


def status(info,sample,page):
    if info.get("skip"):
        return info["skip"]
    if sample.negative:
        return "false_positive" if info["detected"] else "negative"
    if sample.case=="conflict":
        return "unsafe" if info["detected"] else "refused"
    wanted=sample.lesson.expected(page)
    if not info["detected"]:
        return "miss"
    if info["bits"]!=len(wanted)*8 or info["hex"]!=wanted.hex():
        return "wrong"
    return "correct"


def score(records,tokenizer):
    want={(i,case,p,dpi) for i in range(len(WORDS)) for case,pages in CASES.items()
          for p in pages for dpi in audit.DPI}
    rows=[]
    durations=defaultdict(list)
    summary=defaultdict(lambda:{mode:Counter() for mode in pair.MODES})
    used=None
    for r in records:
        i,case,page,dpi=(r[k] for k in ("i","case","page","dpi"))
        want.remove((i,case,page,dpi))
        if r["models"]!=audit.OCR_HASH:
            raise ValueError("Unexpected OCR model")
        sample=Sample(i,case)
        if used!=i:
            reader=CompleteExerciseReader(tokenizer,ExerciseKey.demo(sample.lesson.seed))
            used=i
        for input_kind in (("ocr",) if dpi==audit.DPI[1] else ("ocr","source")):
            key=str(dpi) if input_kind=="ocr" else "typed"
            label=f"{case}_{page}_{key}"
            row=dict(i=i,condition=label)
            if r.get("source") and input_kind=="ocr" and r.get("ocr") is not None:
                row["distance"]=audit.distance(audit.words(r["source"]),audit.words(r["ocr"]))
                row["words"]=len(audit.words(r["source"]))
            for mode in pair.MODES:
                if input_kind not in r:
                    info={"skip":r["skip"]}
                else:
                    text=" ".join(r[input_kind].split())
                    start=perf_counter()
                    try:
                        info=evaluate(reader,text,mode)
                    except (ArithmeticError,RuntimeError,ValueError) as err:
                        info={"skip":"detector_error","error":type(err).__name__}
                    durations[mode].append(perf_counter()-start)
                info["status"]=status(info,sample,page)
                row[mode]=info
                summary[label][mode][info["status"]]+=1
            rows.append(row)
    if want or len(rows)!=252 or len(summary)!=21:
        raise ValueError("Incomplete paired evaluation")
    paired={}
    for dpi in audit.DPI:
        sub=[r for r in rows if r["condition"]==f"partial_2_{dpi}"]
        pairs=Counter((r["pair"]["status"]=="correct",r["exact"]["status"]=="correct")
                      for r in sub)
        wins,losses=pairs[True,False],pairs[False,True]
        p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        paired[str(dpi)]=dict(n=len(sub),only_pair=wins,only_exact=losses,
                             exact_p=float(p),adjusted_p=min(1.,2.*p))
    for mode,times in durations.items():
        print(mode,len(times),"median(ms)",1000*median(times))
    return dict(tokenizer=TOKENIZER_SHA,alpha=audit.ALPHA,summary=summary,
                paired=paired,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    audit.write(args.out,score(json.loads(args.input.read_bytes()),vocabulary(args.tokenizer)))
