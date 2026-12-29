"""Fresh controlled-order examples. Public screeners are evaluated only after scanning."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import audit,sheet,pair_scan,balanced_scan
from wassermark import grammar_structure as gs,grammar_verb as gv

CASES=("normal","partial","conflict","negative")


@dataclass(frozen=True)
class Sample(balanced_scan.Sample):
    @property
    def seed(self):
        return 975401+self.i

    @property
    def value(self):
        return int(np.random.default_rng([975407,self.i]).integers(65536))

    def ordered(self):
        if self.case not in ("negative","conflict"):
            return super().ordered()
        if self.case=="negative":
            rng=np.random.default_rng([975417,self.i])
            options=tuple(zip(*(rng.permutation(n)[:3].tolist() for n in gv.CAPACITY),
                              strict=True))
            style=0
        else:
            rng=np.random.default_rng([634963,self.seed,16,self.value])
            style=int(rng.integers(3))
            options=gv.Exercise(gs.GrammarKey.demo(self.seed),mode="transfer").proposals(
                self.value.to_bytes(2,"big"),rng=rng)
        row=gs.best(options)
        if row is None:
            return {(1,l):None for l in sheet.LANG}
        colors=[j for j in range(3) if j!=row[3]]
        out={}
        for j,lang in enumerate(sheet.LANG):
            main=list(row)
            if self.case=="conflict" and lang=="en":
                main[1]=(main[1]+3)%gv.CAPACITY[1]
            foil=list(row)
            for k in (0,1,5,6):
                foil[k]=(foil[k]+j+1)%gv.CAPACITY[k]
            foil[3]=colors[j]
            phrases=[gs.render(tuple(r),lang,style) for r in (main,foil)]
            if (self.i>>j)&1:
                phrases.reverse()
            out[1,lang]=phrases
        return out


def run(args):
    audit.check_models(args.models)
    args.cache.mkdir(parents=True,exist_ok=True)
    records=[]
    times={150:[]}
    for i in range(16):
        print(f"Scanning {i:02d}",flush=True)
        for label in CASES:
            pdf,body,visible=balanced_scan.document(Sample(i,label))
            dest=args.cache/f"{i:02d}-{label}.json"
            trial=pair_scan.trial(pdf,body,visible,1,150,args.models,dest,times)
            records.append(dict(i=i,case=label,**trial))
    assert len(records)==64
    audit.write(args.out,records)
    if times[150]:
        print("n",len(times[150]),"median(s)",np.median(times[150]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    run(ap.parse_args())
