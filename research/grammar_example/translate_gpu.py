"""Translate the entire S30-G answer without splitting or finding an example."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from research.bilingual_prose.prepare import WEIGHT_SHA,sha
from wassermark.encoders import Translator,batches
from .pilot import fixed_file
from .workload import HERE,MODELS

LIMIT=256


def run(weights,answers):
    import torch

    if sha(weights/"pytorch_model.bin")!=WEIGHT_SHA["en-ru"]:
        raise ValueError("Different Marian weights")
    torch.set_num_threads(1)
    start=time.process_time()
    translator=Translator(weights)
    print("load CPU",time.process_time()-start)
    tok,model=translator.tokenizer,translator.net
    eos=model.config.eos_token_id
    results=[]
    for family in MODELS:
        begin=time.process_time()
        selected=[a for a in answers if a["model"]==family]
        cache={}
        texts=list(dict.fromkeys(r["text"] for r in selected))
        with torch.inference_mode():
            for _,batch in batches(texts,8):
                x=tok(batch,padding=True,truncation=False,return_tensors="pt")
                if x["input_ids"].shape[1]>model.config.max_position_embeddings:
                    raise ValueError("A full reply exceeded the encoder limit")
                ids=model.generate(**x,do_sample=False,num_beams=1,max_new_tokens=LIMIT)
                y=tok.batch_decode(ids,skip_special_tokens=True)
                for text,output,token_ids in zip(batch,y,ids.tolist(),strict=True):
                    # Marian emits decoder_start_token_id, then generated tokens.
                    tokens=token_ids[1:]
                    n=tokens.index(eos)+1 if eos in tokens else len(tokens)
                    cache[text]=dict(text=output,tokens=n,capped=n>=LIMIT)
        for r in selected:
            row={k:r[k] for k in ("source","model","arm")}
            row.update(cache[r["text"]])
            results.append(row)
        print(family,"n",len(selected),"unique",len(texts),"CPU",time.process_time()-begin)
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights",type=Path)
    args=ap.parse_args()
    answers=json.loads((HERE/"gpu_answers.json").read_bytes())
    outputs=run(args.weights,answers)
    fixed_file(HERE/"gpu_translations.json",outputs)
