"""Public bilingual classroom sheets for R10c. No signal in the PDF layout."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from wassermark import event_extra,grammar_verb as gv, grammar_structure as st
from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey

HERE=Path(__file__).parent
OUTPUT=HERE.parents[1]/"output/pdf/s30-lesson.pdf"
SEED=2039
VALUE=2026
WORD="парк"
LANG=("ru","en")
EXTRA=("море","ваза","река","луна","нота","рыба","sunshine","notebook",
       "airplane","keyboard","elephant","building")
FONT_DIR=Path("/usr/share/fonts/truetype")
FONTS={
    "School":("liberation/LiberationSerif-Regular.ttf",
              "9caef765d2e891c10dd73658894f01e660fe0c1c83e0bda7d6edf561d8f623d4"),
    "Title":("liberation/LiberationSerif-Bold.ttf",
             "443a4dbd694b6e4689925947b456e0532e10b19c90fa32eb39ea6c2cd9db9ebd"),
    "Sans":("open-sans/OpenSans-Regular.ttf",
            "e64e508b2aa2880f907e470c4550980ec4c0694d103a43f36150ac3f93189bee"),
    "Strong":("open-sans/OpenSans-Bold.ttf",
              "5894a3649b213cf5b2d673b6e7a871815fd1d120fa68a463592f27db14eae323"),
    "Semi":("open-sans/OpenSans-Semibold.ttf",
            "aa3b0ef53db12e3d45094030cac0e69d384e44cc5978643dd4390041cad546e2"),
}
WIDTH,HEIGHT=A4
LEFT=43.
RIGHT=WIDTH-LEFT
SPAN=RIGHT-LEFT
INK="#132B37"
TEAL="#00635F"
MUTED="#415A67"
LIGHT="#8EA9AD"
WARN="#954417"
# Coordinates in points from the top left. The OCR window stays 5 pt inside.
REGIONS={
    (1,"ru"):(LEFT,203.,RIGHT,303.),
    (1,"en"):(LEFT,351.,RIGHT,451.),
    (2,"ru"):(LEFT,193.,RIGHT,377.),
    (2,"en"):(LEFT,412.,RIGHT,596.),
}
INSET=5.


@dataclass(frozen=True)
class Lesson:
    seed:int
    value:int
    message:str
    negative:bool=False

    def __post_init__(self):
        if not (0<=self.value<65536 and self.seed>=0):
            raise ValueError("Use 0..65535 for the number and a nonnegative demonstration seed")
        if not self.message.isprintable() or not 1<=len(self.message.encode("utf-8"))<=8:
            raise ValueError("The message must have 1..8 printable UTF-8 bytes")
        if self.negative and (self.seed,self.value,self.message)!=(SEED,VALUE,WORD):
            raise ValueError("The unmarked control is fixed")

    def expected(self,page):
        if self.negative:
            return None
        return self.value.to_bytes(2,"big") if page==1 else self.message.encode("utf-8")

    def passages(self):
        if self.negative:
            r=np.random.default_rng(975017)
            options=tuple(zip(*(r.permutation(n)[:3].tolist() for n in gv.CAPACITY),strict=True))
            chosen=st.best(options)
            r=np.random.default_rng(975019)
            rows=tuple(zip(*(r.permutation(event_extra.Q)[:8].tolist() for _ in range(3)),
                           strict=True))
            return {(page,lang):((st.render(chosen,lang,0) if chosen else None) if page==1
                                 else event_extra.render(rows,lang)) for page,lang in REGIONS}
        reader=CompleteExerciseReader(None,ExerciseKey.demo(self.seed))
        body={}
        for lang in LANG:
            # Fresh identical stream for the two realizations of one scenario.
            rng=np.random.default_rng([634963,self.seed,16,self.value])
            body[1,lang]=reader.grammar.write(16,self.value,lang=lang,rng=rng)
            body[2,lang]=reader.events.write(self.message.encode("utf-8"),lang=lang)
        return body


DEMO=Lesson(SEED,VALUE,WORD)


def extra(i):
    if i not in range(len(EXTRA)):
        raise ValueError("Unknown holdout")
    value=int(np.random.default_rng([975007,i]).integers(65536))
    return Lesson(975001+i,value,EXTRA[i])


@lru_cache(maxsize=1)
def register():
    for name,(filename,digest) in FONTS.items():
        path=FONT_DIR/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Different {filename}")
        pdfmetrics.registerFont(TTFont(name,str(path)))


def lines(text,size,width,*,balance=False):
    """Fixed type, greedy against the margin, balanced for the short exercise."""
    words=text.split()
    rows=[]
    for word in words:
        if not rows or pdfmetrics.stringWidth(rows[-1]+" "+word,"School",size)>width:
            rows.append(word)
        else:
            rows[-1]+=" "+word
    if len(rows)==2 and balance:
        options=[(" ".join(words[:j])," ".join(words[j:])) for j in range(1,len(words))]
        a,b=min(options,key=lambda pair:max(pdfmetrics.stringWidth(t,"School",size) for t in pair))
        rows=[a,b]
    if " ".join(rows)!=text or max(pdfmetrics.stringWidth(t,"School",size) for t in rows)>width:
        raise ValueError("The predeclared line wrapping cannot carry this text")
    return rows


class Page:
    def __init__(self,canvas,n):
        self.c=canvas
        self.n=n
        self.visible=[]

    def line(self,x,y,text,font="Sans",size=11,color=INK,*,right=False):
        w=pdfmetrics.stringWidth(text,font,size)
        if right:
            x-=w
        if x<LEFT-.01 or x+w>RIGHT+.01 or not 20<y<HEIGHT-20:
            raise ValueError(f"Line escapes sheet ({x:.1f}, {y:.1f}, {w:.1f}): {text}")
        self.c.setFont(font,size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x,HEIGHT-y,text)
        self.visible.append(text)

    def rule(self,y,x=LEFT,end=RIGHT,color=LIGHT,w=.65):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        self.c.line(x,HEIGHT-y,end,HEIGHT-y)

    def title(self,topic,ru,en):
        self.line(LEFT,38,"WASSERMARK","Strong",10.5,TEAL)
        self.line(LEFT+108,38,topic,"Semi",10.5,MUTED)
        self.line(RIGHT,38,f"0{self.n}  /  02","Strong",10.5,TEAL,right=True)
        self.rule(52,color=TEAL,w=1.2)
        self.line(LEFT,93,ru,"Title",30)
        self.line(LEFT,118,en,"Semi",14,TEAL)

    def box(self,lang,body):
        x,y,end,bottom=REGIONS[self.n,lang]
        self.line(LEFT,y-10,"РУССКИЙ" if lang=="ru" else "ENGLISH","Strong",9.5,WARN)
        self.c.setStrokeColor(HexColor(LIGHT))
        self.c.setLineWidth(.9)
        self.c.rect(x,HEIGHT-bottom,end-x,bottom-y,fill=0,stroke=1)
        if not body:
            return
        size,step=(20.,26.) if self.n==1 else (13.7,17.1)
        paragraph=lines(body,size,SPAN-34,balance=self.n==1)
        v=(y+bottom)/2+.31*size-(len(paragraph)-1)*step/2
        if v-size<y+INSET or v+(len(paragraph)-1)*step+.25*size>bottom-INSET:
            raise ValueError("Passage exceeds fixed OCR region")
        for text in paragraph:
            self.line(LEFT+17,v,text,"School",size)
            v+=step

    def footer(self):
        self.rule(775,color=TEAL,w=1.1)
        self.line(LEFT,794,"Для проверки метки скопируйте только текст внутри одной рамки.",
                  "Semi",10.3,TEAL)
        self.line(LEFT,809,"To check the watermark, copy only the text inside one box.",
                  "Sans",10.2,MUTED)


def grammar(canvas,body):
    p=Page(canvas,1)
    p.title("Грамматика    /    Grammar","Что описывает прилагательное?",
            "What does each adjective describe?")
    p.line(LEFT,151,"Выпишите две пары слов. В каждой паре нужны прилагательное и существительное.",
           "Sans",11.2)
    p.line(LEFT,168,"Write down two pairs of words. Each pair should include an adjective and a noun.",
           "Sans",11.,MUTED)
    for lang in LANG:
        p.box(lang,body[1,lang])
    p.line(LEFT,495,"Человек   /   Person","Semi",12,TEAL)
    p.rule(527)
    p.line(LEFT,566,"Предмет   /   Object","Semi",12,TEAL)
    p.rule(598)
    p.line(LEFT,646,"Замените второе прилагательное. Как изменился смысл?",
           "Semi",11.4)
    p.line(LEFT,666,"Replace the second adjective. How has the meaning changed?",
           "Sans",11.,MUTED)
    p.rule(707)
    p.rule(745)
    p.footer()
    canvas.showPage()
    return " ".join(p.visible)


def orders(canvas,body):
    p=Page(canvas,2)
    p.title("Сверка заказов    /    Checking orders","Кому отправить посылку?",
            "Who should receive each parcel?")
    p.line(LEFT,143,"Сравните две версии одного задания. Все покупатели вымышлены.","Sans",11.2)
    p.line(LEFT,159,"Compare the two versions of this exercise. All the customers are fictional.",
           "Sans",11.,MUTED)
    for lang in LANG:
        p.box(lang,body[2,lang])
    p.line(LEFT,625,"Откуда первый покупатель? Что выбрал последний?","Semi",11.5)
    p.line(LEFT,643,"Where is the first customer from? What did the last customer choose?",
           "Sans",11.,MUTED)
    p.rule(677)
    p.line(LEFT,704,"Как можно перепутать заказы, даже если число посылок верное?","Semi",11.5)
    p.line(LEFT,722,"How could the orders be mixed up even if the parcel count is correct?",
           "Sans",11.,MUTED)
    p.rule(754)
    p.footer()
    canvas.showPage()
    return " ".join(p.visible)


def document(lesson=DEMO,*,allow_empty=False):
    import io
    register()
    block=lesson.passages()
    if not allow_empty and any(text is None for text in block.values()):
        raise ValueError("The fixed three candidates do not support this exercise")
    stream=io.BytesIO()
    canvas=Canvas(stream,pagesize=A4,invariant=1,pageCompression=1)
    canvas.setCreator("Wassermark")
    canvas.setTitle("Wassermark | Учебные задания / Classroom exercises")
    canvas.setAuthor("")
    visible={1:grammar(canvas,block),2:orders(canvas,block)}
    canvas.save()
    return stream.getvalue(),block,visible


def write(lesson,path):
    raw,body,visible=document(lesson)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()!=raw:
        raise FileExistsError("Use a new PDF path")
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(),path)
    return body,visible


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo-key",type=int,default=SEED)
    ap.add_argument("--value",type=int,default=VALUE)
    ap.add_argument("--message",default=WORD)
    ap.add_argument("--pdf",type=Path,default=OUTPUT)
    args=ap.parse_args()
    try:
        write(Lesson(args.demo_key,args.value,args.message),args.pdf)
    except (ValueError,FileExistsError) as e:
        sys.exit(str(e))
