"""One fixed S56-M2 morphology + teacher-forced plausibility screen."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import file_digest,sha256
import json
from pathlib import Path
import resource
import time

import numpy as np

from wassermark.live_ar import SOURCES
from wassermark.wordcode import words
from .syntax import lattice


def cost(llm,text):
    prefix=llm.tokenize("Отрывок из рассказа о себе.\n".encode(),add_bos=False)
    answer=llm.tokenize(text.encode(),add_bos=False)
    if len(answer)>120:
        return None,len(answer)
    llm.reset()
    llm.eval(prefix+answer)
    begin=len(prefix)-1
    total=0.
    for j,t in enumerate(answer):
        row=llm.scores[begin+j]
        largest=float(row.max())
        total+=largest+float(np.log(np.exp(row-largest).sum(dtype=np.float64)))-float(row[t])
    return total,len(answer)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('models',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    from llama_cpp import Llama,__version__
    begin=time.monotonic()
    text=Path(__file__).with_name("fixture.txt").read_text().strip()
    rows=lattice(text)
    name,digest=SOURCES["ar"][2:]
    file=args.models/name
    with file.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("unexpected GGUF")
    llm=Llama(model_path=str(file),n_ctx=160,n_batch=64,n_threads=1,n_threads_batch=1,
              n_gpu_layers=0,logits_all=True,verbose=False)
    start=time.monotonic()
    count=0
    data=[]
    for row in rows:
        rec=[]
        n=len(words(row[0].text))
        for variant in row:
            loss,tokens=(None,None)
            if time.monotonic()-start<180 and count<192:
                loss,tokens=cost(llm,variant.text)
                count+=1
            base=loss if not rec else rec[0]['nll']
            excess=None if base is None or loss is None else (loss-base)/n
            rec.append(dict(**asdict(variant),nll=loss,tokens=tokens,excess=excess,
                            accepted=not rec or excess is not None and excess<=1.))
        data.append(rec)
        print(len(data),sum(map(len,data)),count,round(time.monotonic()-start,2),flush=True)
    result=dict(profile='S56-M2',source=sha256(text.encode()).hexdigest(),weights=digest,
                version=__version__,seconds=dict(load=start-begin,score=time.monotonic()-start),
                tested=count,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=data)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
