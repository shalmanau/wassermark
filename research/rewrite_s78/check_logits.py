"""Recheck S78-A teacher forcing against ordinary single-output llama.eval."""
from pathlib import Path
import argparse
import resource
from time import perf_counter

import numpy as np

from .batch import Packed, prompt, top_ids, normalized
from .source import save

FIXTURE = ("В воскресенье школьники вышли к реке, переправились на другой берег "
           "и дошли по тропинке до старого моста. К вечеру ребята вернулись домой.")


def compare(net,fragment):
    llm=net.llm
    targets=net.encode(FIXTURE)
    if len(targets)<=llm.n_batch:
        raise ValueError("This test must cross a logit block")
    standard=llm.tokenize(prompt(fragment).encode(),add_bos=False,special=True)
    split=prompt("").index("<|im_end|>",prompt("").index("<|im_start|>user"))
    before=llm.tokenize(prompt("")[:split].encode(),add_bos=False,special=True)
    before+=net.encode(fragment)
    before+=llm.tokenize(prompt("")[split:].encode(),add_bos=False,special=True)
    if standard!=before:
        raise ValueError("Whole vs split tokenization mismatch")
    packed=net.evaluate(fragment,targets,set(range(len(targets))))
    scores=[]
    llm.reset()
    llm.eval(standard)
    for i, t in enumerate(targets):
        if i:
            llm.eval([targets[i-1]])
        raw=np.ctypeslib.as_array(llm._ctx.get_logits(),shape=(llm.n_vocab(),))
        picked=packed[i][0]
        shared=len(set(picked)&set(top_ids(raw)))
        argmax=int(picked[packed[i][1].argmax()])
        row=dict(top1=bool(argmax==int(raw.argmax())),top64_overlap=shared)
        for label,j in (("current",i),("previous",i-1),("next",i+1)):
            if j in packed:
                ids,logp=packed[j]
                row[label]=float(np.abs(normalized(raw,ids)-logp).mean())
        scores.append(row)
    summary={k:float(np.mean([r[k] for r in scores if k in r]))
             for k in ("top1","top64_overlap","current","previous","next")}
    summary["all_rows"]=scores
    summary["ok"]=(summary["current"]*5<min(summary["previous"],summary["next"])
                   and summary["top1"]>=.90 and summary["top64_overlap"]>=55)
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("models",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    start=perf_counter()
    net=Packed(args.models,1)
    results={name:compare(net,src) for name,src in (("conditioned",FIXTURE),("empty",""))}
    save(args.output,dict(seconds=perf_counter()-start,sha256=net.sha256,
             peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,observed=results))
    for k,data in results.items():
        print(k,{k:x for k,x in data.items() if k!="all_rows"})
