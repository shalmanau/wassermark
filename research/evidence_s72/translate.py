"""Use pinned local Marian checkpoints. No external service receives prompts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

from wassermark.encoders import Translator, OPUS_DE, OPUS_RU
from research.trace_s49.cpu import save
from .text import HERE, load


def run(models,name="johnson",target="translations"):
    bank=load(name)
    data=bank["core"]+bank["extra"]
    collected={}
    for lang,source in (("ru",OPUS_RU),("de",OPUS_DE)):
        path=models/("en-"+lang)
        start=perf_counter()
        net=Translator(path)
        t=perf_counter()
        text=net.translate(data,batch_size=8,beams=1)
        if not all(s.strip() for s in text) or len(text)!=len(data):
            raise ValueError("empty translation")
        collected[lang]=dict(translation=text,source=source,load_s=t-start,seconds=perf_counter()-t)
        print(lang,len(text),collected[lang]["seconds"],flush=True)
        del net
    save(HERE/(target+".json"),dict(source=hashlib.sha256((HERE/(name+".json")).read_bytes()).hexdigest(),
                                     outputs=collected))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    run(cli.parse_args().models)
