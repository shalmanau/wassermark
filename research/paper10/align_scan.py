"""Fresh grammar pages. The reader need not know which printing style is in use."""
import argparse
from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from . import audit,sheet,pair_scan
from wassermark import grammar_structure as gs,grammar_verb as gv

CASES=("normal","partial","conflict","distractor","negative")
FOIL="После дождя грустный повар нашёл красный шарф возле школы."


@dataclass(frozen=True)
class Sample:
    i:int
    case:str

    @property
    def seed(self):
        return 975201+self.i

    @property
    def value(self):
        return int(np.random.default_rng([975207,self.i]).integers(65536))

    def passages(self):
        if self.case=="negative":
            rng=np.random.default_rng([975217,self.i])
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
        if self.case=="conflict":
            altered=(row[0],(row[1]+1)%gv.ge.Q,*row[2:])
            en=gs.render(altered,"en",style)
        return {(1,"ru"):ru,(1,"en"):en}


def document(sample):
    body=sample.passages()
    sheet.register()
    stream=io.BytesIO()
    canvas=sheet.Canvas(stream,pagesize=sheet.A4,invariant=1,pageCompression=1)
    canvas.setCreator("Wassermark")
    canvas.setTitle("Language practice")
    canvas.setAuthor("")
    if sample.i%3==0 and sample.case!="distractor":
        visible=sheet.grammar(canvas,body)
    else:
        p=sheet.Page(canvas,1)
        p.line(sheet.LEFT,64,"Работа с текстом","Title",27)
        p.line(sheet.LEFT,92,"Language practice","Semi",15,sheet.TEAL)
        p.rule(106)
        y=146
        def paragraph(text):
            nonlocal y
            for line in sheet.lines(text,18.,sheet.SPAN):
                p.line(sheet.LEFT,y,line,"School",18.)
                y+=24
            y+=24
        if sample.case=="distractor":
            p.line(sheet.LEFT,y,"Для разминки прочитайте фразу.","Semi",12)
            y+=30
            paragraph(FOIL)
        p.line(sheet.LEFT,y,"Теперь сравните два перевода. Какие слова описывают человека и вещь?",
               "Sans",11.)
        y+=22
        p.line(sheet.LEFT,y,"Which words tell you about the person and the object in these two versions?",
               "Sans",11.,sheet.MUTED)
        y+=45
        for lang in (("en","ru") if sample.i%2 else sheet.LANG):
            if body[1,lang]:
                paragraph(body[1,lang])
        p.line(sheet.LEFT,y,"Запишите пары слов. Насколько совпадают описания?","Sans",12.)
        y+=42
        p.rule(y)
        p.rule(y+45)
        p.line(sheet.LEFT,y+90,"How would you change a detail without changing the rest?","Sans",12.)
        p.rule(y+130)
        visible=" ".join(p.visible)
        canvas.showPage()
    canvas.save()
    return stream.getvalue(),body,{1:visible}


def scan(args):
    audit.check_models(args.models)
    args.cache.mkdir(parents=True,exist_ok=True)
    records=[]
    times={dpi:[] for dpi in audit.DPI}
    for i in range(12):
        print(f"Scanning {i:02d}",flush=True)
        for label in CASES:
            pdf,body,visible=document(Sample(i,label))
            for dpi in audit.DPI:
                dest=args.cache/f"{i:02d}-{label}-{dpi}.json"
                trial=pair_scan.trial(pdf,body,visible,1,dpi,args.models,dest,times)
                records.append(dict(i=i,case=label,**trial))
    assert len(records)==120
    audit.write(args.out,records)
    for dpi,series in times.items():
        if series:
            print(dpi,"n",len(series),"median(s)",np.median(series))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    scan(ap.parse_args())
