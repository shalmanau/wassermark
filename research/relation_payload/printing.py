"""S19. Render the public exercise and score page one from greyscale pixels only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from research.sentence_bytes.printing import distance, pixels
from wassermark.relation_payload import RelationGame, extract_graph
from .tasks import HERE, cases


LANGUAGE = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
FONTS = {
    "Text": "liberation/LiberationSerif-Regular.ttf",
    "Head": "liberation/LiberationSerif-Bold.ttf",
    "Sans": "dejavu/DejaVuSans.ttf",
    "Label": "dejavu/DejaVuSans-Bold.ttf",
    "Mono": "dejavu/DejaVuSansMono.ttf",
}
ROOT = Path("/usr/share/fonts/truetype")
W,H = A4
L = 50
C = W-2*L
INK = "#162E34"
TEAL = "#006158"
EMBER = "#A6461D"
RULE = "#97BCB4"


class Page:
    def __init__(self,canvas):
        self.c = canvas
        self.visible = []

    def line(self,x,y,text,font="Sans",size=11,color=INK):
        assert x+pdfmetrics.stringWidth(text,font,size) <= W-L+.01 and y>24, text
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font,size)
        self.c.drawString(x,y,text)
        self.visible.append(text)

    def rule(self,y,x=L,width=C,color=RULE):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(.9)
        self.c.line(x,y,x+width,y)

    def top(self,tag,title):
        self.line(L,H-49,tag,"Label",9.5,EMBER)
        self.line(L,H-86,title,"Head",31,TEAL)
        self.rule(H-101,color=TEAL)
        return H-127

    def wrap(self,y,text,font,size,lead,color=INK):
        current = ""
        for word in text.split():
            chunk = (current+" "+word).strip()
            if pdfmetrics.stringWidth(chunk,font,size)>C:
                self.line(L,y,current,font,size,color)
                y -= lead
                current = word
            else:
                current = chunk
        self.line(L,y,current,font,size,color)
        return y-lead

    def heading(self,y,title):
        self.line(L,y,title,"Label",11.3,TEAL)
        return y-21


def puzzle(canvas,entry):
    p = Page(canvas)
    y = p.top("A LIBRARY READING CHALLENGE","The animal orchestra")
    original = entry["text"]
    assert re.findall(r"\bred\b",original)==["red"]
    edited = re.sub(r"\bred\b","scarlet",original)
    intro,first,second,question = edited.split("\n\n")
    y = p.wrap(y,intro,"Text",13.3,18.3)
    y = p.heading(y-11,"The envelopes")
    y = p.wrap(y,first,"Text",13.3,18.3)
    y = p.heading(y-11,"Inside the gallery")
    left,right = second.rsplit(" Finally,",1)
    y = p.wrap(y,left,"Text",13.3,18.3)
    y = p.wrap(y,"Finally,"+right,"Text",13.3,18.3)
    p.rule(y-3)
    y -= 25
    for sentence in re.split(r"(?<=\?) ",question):
        y = p.wrap(y,sentence,"Head",13.3,17.3,TEAL)
    assert y>80,y
    for j,title in enumerate(("Artist","City","Frame colour")):
        x = L+j*(C+15)/3
        p.line(x,70,title,"Label",9.6,EMBER)
        p.rule(43,x,(C-30)/3)
    canvas.showPage()
    return " ".join(p.visible)


def jury(canvas,entry):
    p = Page(canvas)
    y = p.top("WASSERMARK    /    S19     ДЛЯ ЖЮРИ","Что спрятано в рисунках")
    assert entry["solution"]==("Anna","Athens","pink") and entry["data"]=="парк".encode()
    blocks = [
        ("Решение школьной задачи",
         "Гитару на репетицию принесла белка. У рисунка с белкой розовая рамка. "
         "Рисунок пришёл из Афин, его подписала Анна. "
         "В поля на первом листе можно вписать Anna, Athens и pink."),
        ("Второй ответ",
         "У каждого животного свой художник, город, инструмент и цвет рамки. "
         "Можно менять порядок целых подсказок. Значение несут сами соответствия. "
         "По заданному числу программа выбирает четыре таблицы соответствий, "
         "а при чтении восстанавливает по тексту таблицы и находит исходное число."),
        ("Что изменилось на листе",
         "В подсказке про сову слово red заменено на scarlet. Человек поймёт, "
         "что рамка алая, но детектор не знает этого слова. Девять остальных "
         "цветов уже заняты, так что пропуск восполняется однозначно."),
    ]
    for i,(tag,body) in enumerate(blocks):
        y = p.heading(y,tag)
        y = p.wrap(y,body,"Sans",11.3,16.3)-12
    p.rule(y+5,color=TEAL)
    p.line(L,y-26,"парк","Label",24,TEAL)
    p.line(L+112,y-24,"d0 bf   d0 b0   d1 80   d0 ba","Mono",15,INK)
    p.line(L,y-47,"Четыре буквы в UTF-8 занимают восемь байтов. Канал вмещает любые 64 бита.",
           "Sans",10,INK)
    p.rule(y-63,color=TEAL)
    y = p.heading(y-91,"Как проверить")
    y = p.wrap(y,
        "Сохраните только текст первой страницы в файле game.txt. В каталоге "
        "проекта с установленной библиотекой выполните команду. "
        "Строки соединяются один раз до чтения.",
        "Sans",11.3,16.3)-4
    p.line(L,y,"python -m research.relation_payload.cli read --seed 619211 \\","Mono",10.2,TEAL)
    p.line(L,y-16,"    --input game.txt --join-lines","Mono",10.2,TEAL)
    y = p.wrap(y-43,
        "Публичный seed 619211 нужен только для повтора опыта. "
        "По умолчанию порог ложной выдачи равен 0,1% для фиксированного "
        "постороннего текста и новой случайной карты. Один открытый пример "
        "не доказывает авторство и не гарантирует сохранность при переводе.",
        "Sans",10.6,15)
    assert y>32,y
    canvas.showPage()


def write(pdf,entry):
    for name,file in FONTS.items():
        pdfmetrics.registerFont(TTFont(name,str(ROOT/file)))
    pdf.parent.mkdir(exist_ok=True,parents=True)
    canvas = Canvas(str(pdf),pagesize=A4,invariant=1,pageCompression=1)
    canvas.setAuthor("")
    canvas.setCreator("")
    canvas.setTitle("")
    text = puzzle(canvas,entry)
    jury(canvas,entry)
    canvas.save()
    return text


def score(text,ref,entry):
    def tokens(t):
        return re.findall("[a-z]+",t.lower())
    words,expected = tokens(text),tokens(ref)
    graph = extract_graph(text)
    losses = [len(g-h) for g,h in zip(entry["graph"],graph,strict=True)]
    extra = [len(h-g) for g,h in zip(entry["graph"],graph,strict=True)]
    hit = RelationGame(entry["seed"]).decode(text)
    return dict(words=len(words),distance=distance(expected,words),
                lost=losses,extra=extra,detected=hit.detected,p=hit.p,
                code=hit.data.hex() if hit.data else None,
                full=hit.detected and hit.data==entry["data"])


def test(pdf,entry,ref,model,folder):
    if sha256((model/"eng.traineddata").read_bytes()).hexdigest()!=LANGUAGE:
        raise ValueError("language model changed")
    folder.mkdir(exist_ok=True,parents=True)
    info = dict(pdf_sha256=sha256(pdf.read_bytes()).hexdigest(),language=LANGUAGE,
                fonts={name:sha256((ROOT/file).read_bytes()).hexdigest()
                       for name,file in FONTS.items()},
                tesseract=subprocess.check_output(["tesseract","--version"]).decode().splitlines()[0],
                poppler=subprocess.check_output(["pdftoppm","-v"],stderr=subprocess.STDOUT).decode().splitlines()[0],
                visible=score(ref,ref,entry),ocr={})
    for dpi in (300,150):
        pgm = pixels(pdf,1,dpi)
        transcript = subprocess.check_output(
            ["tesseract","stdin","stdout","--tessdata-dir",str(model),"-l","eng",
             "--psm","6","--dpi",str(dpi)],input=pgm,
            env=dict(os.environ,OMP_NUM_THREADS="1",OMP_THREAD_LIMIT="1")).decode()
        (folder/f"ocr-{dpi}.txt").write_text(transcript,encoding="utf-8")
        result = score(" ".join(transcript.split()),ref,entry)
        result["pixels_sha256"] = sha256(pgm).hexdigest()
        info["ocr"][dpi] = result
        print(dpi,result,flush=True)
    (folder/"print.json").write_text(json.dumps(info,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf",type=Path,default=HERE.parents[1]/"output/pdf/s19-game.pdf")
    parser.add_argument("--model",type=Path,default=Path("/usr/share/tesseract-ocr/5/tessdata"))
    parser.add_argument("--output",type=Path,default=HERE/"printed")
    parser.add_argument("--ocr",action="store_true")
    args = parser.parse_args()
    entry = cases()[2]
    ref = write(args.pdf,entry)
    if args.ocr:
        test(args.pdf,entry,ref,args.model,args.output)


if __name__=="__main__":
    main()
