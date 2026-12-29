"""S50-F. Three fixed public keys per language on matched S36-C controls."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import beta, binomtest

from research.word_boundary.workload import KEYS as RU
from research.word_boundary_en.workload import KEYS as EN
from wassermark.lexical_pivot import Lexicon, Reader, WEIGHTS, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import cutoffs, tail
from wassermark.wordcode import MIN_WORDS, words
from .batch import ALPHAS, thresholds

HERE = Path(__file__).parent
KEYS = {"ru":RU, "en":EN}
MODES = ("W","H")
HALF = {"ru":5956, "en":6000}


def inputs(folder,lang):
    src = HERE.parent/("word_controls" if lang=="en" else "word_calibration")
    raw = (folder/"data.json").read_bytes()
    if raw!=(src/"data.json").read_bytes():
        raise ValueError("Inputs do not match S36-C")
    meta = json.loads(raw)
    for name,p in meta["groups"].items():
        data = (folder/(name+".json")).read_bytes()
        if hashlib.sha256(data).hexdigest()!=p["sha"]:
            raise ValueError("Control checksum mismatch")
        pairs = json.loads(data)
        if len(pairs)!=2*HALF[lang]:
            raise ValueError("Unexpected group size")
        yield name,[row[1] for row in pairs]


@lru_cache(maxsize=1024)
def grid(total,weight):
    return tuple(int(n) for n in thresholds(total,weight))


class Fast:
    """Independent grouped pass. Share spelling and integer thresholds only."""
    def __init__(self,lex,lang):
        self.keys = [np.random.default_rng([8,k]).bytes(32) for k in KEYS[lang]]
        fields = [sample_key(key) for key in self.keys]
        self.path = lru_cache(maxsize=131072)(lex.path)
        self.head = cutoffs(3)

        @lru_cache(maxsize=131072)
        def keyed(term,parts):
            event = term,parts
            return tuple(fn(event) for fn in fields)
        self.value = keyed

    def scores(self,text):
        terms = words(text)
        if len(terms)<MIN_WORDS:
            return [[1.,1.,1.],[1.,1.,1.]]
        groups = {}
        for a,b in zip(terms,terms[1:]):
            p = self.path(b)
            g = a,p[0]
            if g not in groups:
                groups[g] = set()
            if len(p)>=2:
                groups[g].add(p[:2])
            if len(p)>=3:
                groups[g].add(p)
        wsum,hsum = [0]*3,[0]*3
        for (a,h),inside in groups.items():
            first = self.value(a,(h,))
            hs = [bisect_right(self.head,x) for x in first]
            if inside:
                S = 4+sum(WEIGHTS["W"][len(p)-1] for p in inside)
                field = grid(S,4)
                ws = [bisect_right(field,x) for x in first]
                for p in inside:
                    more = grid(S,WEIGHTS["W"][len(p)-1])
                    for j,v in enumerate(self.value(a,p)):
                        ws[j] = max(ws[j],bisect_right(more,v))
            else:
                ws = hs
            for i in range(3):
                wsum[i] += ws[i]
                hsum[i] += hs[i]
        n = len(groups)
        return [[tail(n,s) for s in per] for per in (wsum,hsum)]


def score(lex,root,lang,out):
    data = {}
    runner = Fast(lex,lang)
    for name,items in inputs(root,lang):
        start = time.perf_counter()
        values = np.empty((len(items),2,3))
        for i,text in enumerate(items):
            v = np.asarray(runner.scores(text))
            if i<8 or i%1000==0:
                reference = [[Reader(lex,k,mode=m).detect(text) for k in runner.keys] for m in MODES]
                if not np.array_equal(v,reference):
                    raise ValueError(f"{name} {i} scalar and grouped readers differ")
            values[i] = v
            if (i+1)%2000==0 or i+1==len(items):
                print(lang,name,i+1,round(time.perf_counter()-start,1),flush=True)
        data[name] = values
        np.savez_compressed(out/(lang+"_controls.npz"),**data)
    return data


def calibrated(value,refs):
    corrected = np.array(value,dtype=float)
    for ref in refs:
        rank = (1+np.searchsorted(np.sort(ref),value,side="right"))/(len(ref)+1)
        corrected = np.maximum(corrected,rank)
    return corrected


def summarize(data,lang):
    result = []
    half = HALF[lang]
    if set(data)!=({"human","chat","wiki"} if lang=="ru" else {"human","chat"}):
        raise ValueError("Incomplete source")
    for mode_i,mode in enumerate(MODES):
        for key_i,key in enumerate(KEYS[lang]):
            ref = [group[:half,mode_i,key_i] for group in data.values()]
            for source,arr in data.items():
                values = arr[half:,mode_i,key_i]
                assert len(values)==half and np.all((0<=values)&(values<=1)) and np.isfinite(values).all()
                adjusted = calibrated(values,ref)
                for rule,x in [("raw",values),("calibrated",adjusted)]:
                    for alpha in ALPHAS:
                        hits = int((x<=alpha).sum())
                        p = float(binomtest(hits,half,alpha,alternative="greater").pvalue)
                        high = 1. if hits==half else float(beta.ppf(.95,hits+1,half-hits))
                        result.append(dict(language=lang,mode=mode,key=key,source=source,
                                           alpha=alpha,rule=rule,n=half,hits=hits,upper95=high,
                                           p_excess=p,flag=p<.05/60))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('lang',choices=KEYS)
    cli.add_argument('folder',type=Path)
    cli.add_argument('tok')
    cli.add_argument('--out',type=Path,default=HERE)
    cli.add_argument('--analyze',action='store_true')
    arg = cli.parse_args()
    if arg.analyze:
        with np.load(arg.out/(arg.lang+"_controls.npz"),allow_pickle=False) as results:
            sample = dict(results)
    else:
        sample = score(Lexicon(vocabulary(arg.tok)),arg.folder,arg.lang,arg.out)
    findings = summarize(sample,arg.lang)
    print("cells",len(findings),"flags",sum(item["flag"] for item in findings))
    (arg.out/(arg.lang+"_controls.json")).write_text(json.dumps(findings,indent=2,allow_nan=False)+"\n")
