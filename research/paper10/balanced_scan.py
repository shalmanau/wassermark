"""Balanced placement of a translated pair among two unrelated variants."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from . import audit,sheet,pair_scan
from wassermark import grammar_structure as gs,grammar_verb as gv

CASES=("normal","partial","negative")


@dataclass(frozen=True)
class Sample:
    i:int
    case:str

    @property
    def seed(self):
        return 975301+self.i

    @property
    def value(self):
        return int(np.random.default_rng([975307,self.i]).integers(65536))

    def ordered(self):
        if self.case=="negative":
            rng=np.random.default_rng([975317,self.i])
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
        ru,en=(gs.render(row,lang,style) for lang in sheet.LANG)
        if self.case=="partial":
            _,desc,person,prop,obj,_=gv.ge.concepts(row[:6])
            old=prop["forms"][obj["g"]]+" "+obj["form"]
            assert ru.count(old)==1
            ru=ru.replace(old,obj["form"])
            article="an" if person["en"][0] in "aeio" else "a"
            bare=article+" "+person["en"]
            phrase=gv.ge._article(desc["en"],person["en"])
            assert en.lower().count(phrase)==1
            en=en.replace(phrase,bare).replace(phrase.capitalize(),bare.capitalize())
        colors=[j for j in range(3) if j!=row[3]]
        def foil(lang,j):
            copy=list(row)
            for k in (0,1,5,6):
                copy[k]=(copy[k]+j+1)%gv.CAPACITY[k]
            copy[3]=colors[j]
            return gs.render(tuple(copy),lang,style)
        out={}
        for j,(lang,primary) in enumerate((("ru",ru),("en",en))):
            terms=[primary,foil(lang,j)]
            if (self.i>>j)&1:
                terms.reverse()
            out[1,lang]=terms
        return out


def document(task):
    body=task.ordered()
    sheet.register()
    stream=io.BytesIO()
    canvas=sheet.Canvas(stream,pagesize=sheet.A4,invariant=1,pageCompression=1)
    canvas.setCreator("Wassermark")
    canvas.setTitle("Language practice")
    canvas.setAuthor("")
    p=sheet.Page(canvas,1)
    p.line(sheet.LEFT,64,"Найдите пару","Title",27)
    p.line(sheet.LEFT,92,"Find the matching sentences","Semi",15,sheet.TEAL)
    p.rule(106)
    p.line(sheet.LEFT,140,"Только два предложения передают один сюжет. Какие детали совпали?",
           "Sans",11.)
    p.line(sheet.LEFT,162,"One pair tells the same story. Which details do the two sentences share?",
           "Sans",11.,sheet.MUTED)
    y=213
    for lang in (("en","ru") if task.i&4 else sheet.LANG):
        for phrase in body[1,lang] or []:
            for line in sheet.lines(phrase,18.,sheet.SPAN):
                p.line(sheet.LEFT,y,line,"School",18.)
                y+=24
            y+=28
        y+=20
    p.line(sheet.LEFT,y,"Поясните свой выбор.     Explain your answer.","Sans",12.)
    p.rule(y+40)
    p.rule(y+85)
    canvas.showPage()
    canvas.save()
    return stream.getvalue(),body,{1:" ".join(p.visible)}


def run(args):
    audit.check_models(args.models)
    args.cache.mkdir(parents=True,exist_ok=True)
    records=[]
    times={150:[]}
    for i in range(16):
        print(f"Scanning {i:02d}",flush=True)
        for label in CASES:
            pdf,body,visible=document(Sample(i,label))
            dest=args.cache/f"{i:02d}-{label}.json"
            trial=pair_scan.trial(pdf,body,visible,1,150,args.models,dest,times)
            records.append(dict(i=i,case=label,**trial))
    assert len(records)==48
    audit.write(args.out,records)
    if times[150]:
        print("n",len(times[150]),"median(s)",np.median(times[150]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    run(ap.parse_args())
