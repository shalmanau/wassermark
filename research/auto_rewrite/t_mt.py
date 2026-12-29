"""S24-T. Translate one slot at a time; save both model outputs and exact runtime."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
from pathlib import Path
import time

from wassermark.encoders import OPUS_DE,OPUS_RU,Translator,batches
from wassermark.sentence_payload import segments
from .drafts import HERE,load,dump,fingerprint
from .t_audit import approved,positions


def entries():
    items = []
    for doc,i,slot,singles in positions(approved()):
        for j,s in enumerate([slot]+singles):
            text = s["body"]+slot["terminator"]
            items.append(dict(uid=len(items),doc=doc,i=i,j=j,en=text))
    return items


def translate(model,texts,batch):
    import torch

    out = [None]*len(texts)
    tok = model.tokenizer
    with torch.inference_mode():
        for indices,values in batches(texts,batch):
            x = tok(values,padding=True,truncation=False,return_tensors="pt")
            if x["input_ids"].shape[1]>256:
                raise ValueError("unexpected source length")
            paths = model.net.generate(**x,do_sample=False,num_beams=1,max_new_tokens=96)
            for i,seq in zip(indices,paths.tolist(),strict=True):
                if seq[0]!=model.net.config.decoder_start_token_id:
                    raise ValueError("unexpected decoder start")
                ended = tok.eos_token_id in seq[1:]
                text = tok.decode(seq,skip_special_tokens=True)
                out[i] = dict(text=text,ended=ended,sentences=len(segments(text)))
    return out


def run(root,repeat):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = entries()
    if repeat:
        used = set(load(HERE/"t_tech.json")["used"])
        rows = [r for r in rows if r["uid"] in used]
    batch = 1 if repeat else 12
    start,wall = time.process_time(),time.monotonic()
    report = dict(versions={k:importlib.metadata.version(k) for k in ("torch","transformers","numpy")},
                  dtype="float32",device="cpu",batch=batch,max_new_tokens=96,beams=1,items=rows)
    for lang,pin in (("de",OPUS_DE),("ru",OPUS_RU)):
        raw = load(HERE.parent/f"relation_payload/mt_{lang}_run.json")["weights_sha256"]
        path = root/f"en-{lang}"
        if fingerprint(path/"pytorch_model.bin")!=raw:
            raise ValueError("translation model weights differ")
        model = Translator(path,device="cpu")
        texts = [r["en"] for r in rows]
        clock = time.process_time()
        out = translate(model,texts,batch)
        for r,v in zip(rows,out,strict=True):
            r[lang] = v
        report[lang] = dict(pin=pin,weights_sha256=raw,n=len(out),cpu=time.process_time()-clock,
                            truncated=sum(not v["ended"] for v in out),
                            changed_slots=sum(v["sentences"]!=1 for v in out))
        print(lang,report[lang],flush=True)
        del model
        gc.collect()
    report.update(cpu=time.process_time()-start,wall=time.monotonic()-wall)
    dump(HERE/("t_repeat.json" if repeat else "t_batch.json"),report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--repeat",action="store_true")
    run(**vars(p.parse_args()))
