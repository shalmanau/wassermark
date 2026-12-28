"""S12r print demonstration. Render first, then OCR only sanitized pixel matrices."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from research.rewriting.editorial import render
from research.rewriting.evaluate import distance
from wassermark.sentence_payload import segments
from wassermark.sentence_rate import RateSentenceBytes
from wassermark.wordcode import words
from .common import FOLDER, dump, key, source

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
FONT_HASH = "8cb29f7db250ebb2551a6ce2c1e0bfd5a0eb520e9e233370db0493e82e1f36f7"
RUS_HASH = "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225"
WORD = "парк"


def lines(sentences,size):
    edges = [0,4,7,12,15,21]
    assert len(sentences)==edges[-1]
    result = []
    for a,b in zip(edges,edges[1:]):
        if result:
            result.append(None)
        current = ""
        for word in " ".join(sentences[a:b]).split():
            candidate = (current+" "+word).strip()
            if pdfmetrics.stringWidth(candidate,"Body",size) > A4[0]-112:
                assert current
                result.append(current)
                current = word
            else:
                current = candidate
        result.append(current)
    return result


def page(c,sentences):
    for step in range(122,89,-1):
        size = step/10
        lead = size*19/12.2
        rows = lines(sentences,size)
        height = sum(lead if row else 7 for row in rows)
        if height <= 734:
            break
    else:
        raise ValueError("the page did not fit")
    c.setFont("Body",size)
    y = (A4[1]+height)/2-size
    for row in rows:
        if row:
            c.drawString(56,y,row)
        y -= lead if row else 7.
    c.showPage()
    return dict(font=size,leading=lead,lines=sum(bool(s) for s in rows))


def write(pdf):
    if sha256(FONT.read_bytes()).hexdigest()!=FONT_HASH:
        raise ValueError("font changed")
    pdfmetrics.registerFont(TTFont("Body",str(FONT)))
    src,alt = source("sky")
    r = RateSentenceBytes(key(2039))
    p = r.prepare(src)
    pdf.parent.mkdir(exist_ok=True,parents=True)
    c = Canvas(str(pdf),pagesize=A4,invariant=1,pageCompression=1)
    c.setAuthor("")
    c.setCreator("")
    c.setTitle("")
    result = []
    for value,tag in ((WORD,9),(WORD.encode(),8)):
        out = p.encode(value)
        if not out:
            raise ValueError("the predeclared payload is unavailable")
        visible = render(src,out)
        visible[0] = alt[0]
        answer = " ".join(visible)
        h = r.decode(answer)
        assert h.data == WORD.encode() and h.family == tag
        info = page(c,visible)
        result.append(dict(family=tag,source=out.text,text=answer,
                           changed_fragments=len(out.changed),layout=info))
    c.save()
    return result


def pixels(pdf,number,dpi):
    pgm = subprocess.check_output(["pdftoppm","-f",str(number),"-l",str(number),"-gray",
                                   "-singlefile","-r",str(dpi),str(pdf)])
    match = re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\n",pgm)
    if not match:
        raise ValueError("unexpected Poppler PGM header")
    width,height = map(int,match.groups())
    raw = pgm[match.end():]
    assert len(raw) == width*height
    return f"P5\n{width} {height}\n255\n".encode("ascii")+raw


def read_pixels(blob,dpi,model):
    return subprocess.check_output(
        ["tesseract","stdin","stdout","--tessdata-dir",str(model),"-l","rus",
         "--psm","6","--dpi",str(dpi)],
        input=blob,env=dict(os.environ,OMP_NUM_THREADS="1",OMP_THREAD_LIMIT="1")
    ).decode("utf-8")


def compare(a,b,r):
    left,right = segments(a),segments(b)
    result = dict(before_words=len(words(a)),after_words=len(words(b)),
                  before_segments=len(left),after_segments=len(right),
                  word_distance=distance(words(a),words(b)))
    if len(left)==len(right):
        seq = zip(r.symbols(a),r.symbols(b),strict=True)
        result.update(
            changed_segments=[j for j,(x,y) in enumerate(zip(left,right,strict=True),1) if x!=y],
            changed_symbols=[j for j,(x,y) in enumerate(seq,1) if x!=y])
    return result


def run(pdf,model,output):
    if sha256((model/"rus.traineddata").read_bytes()).hexdigest()!=RUS_HASH:
        raise ValueError("language model changed")
    output.mkdir(exist_ok=True,parents=True)
    pages = write(pdf)
    report = dict(pdf_sha256=sha256(pdf.read_bytes()).hexdigest(),font=FONT_HASH,
                  language=RUS_HASH,pages=[])
    for j,item in enumerate(pages,1):
        source_text,body = item.pop("source"),item.pop("text")
        item["rewrite"] = compare(source_text,body,RateSentenceBytes(key(2039)))
        results = item["ocr"] = {}
        for dpi in (300,150):
            pgm = pixels(pdf,j,dpi)
            start = perf_counter()
            text = read_pixels(pgm,dpi,model)
            seconds = perf_counter()-start
            # This reader receives only Tesseract's literal output.
            r = RateSentenceBytes(key(2039))
            h = r.decode(text)
            correct = h.detected and h.data==WORD.encode() and h.family==item["family"]
            got = results[dpi] = dict(
                detected=h.detected,correct=correct,reason=h.reason,p=h.p,
                text_sha256=sha256(text.encode()).hexdigest(),
                pgm_sha256=sha256(pgm).hexdigest(),ocr_seconds=seconds,
                from_printed=compare(body,text,r),from_original=compare(source_text,text,r))
            if h.detected:
                got.update(family=h.family,data=h.data.hex(),representation=h.representation,
                           index_bits=h.index_bits)
            (output/f"ocr-{j}-{dpi}.txt").write_text(text,encoding="utf-8")
            print(j,dpi,got["correct"],got["from_printed"],flush=True)
        report["pages"].append(item)
    dump(output/"print.json",report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path,help="directory with the pinned rus.traineddata")
    p.add_argument("--pdf",type=Path,default=Path("output/pdf/s12r-paper.pdf"))
    p.add_argument("--output",type=Path,default=FOLDER/"printed")
    run(**vars(p.parse_args()))
