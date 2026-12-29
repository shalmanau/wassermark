"""S24d. Frozen-prefix overlap under two off-the-shelf translation models."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
from pathlib import Path
import time

from wassermark.encoders import Translator,OPUS_DE,OPUS_RU,batches
from .drafts import HERE,dump,load,fingerprint
from .internal import material


def jobs(docs):
    rows = []
    for doc in docs:
        for i,s in enumerate(doc["slots"]):
            singles = [v for v in s["eligible"] if v["keep"] and len(v["edits"])==1]
            if not singles:
                continue
            rows.append(dict(doc=doc["id"],slot=i,original=s["body"]+s["terminator"],
                             choices=[dict(idx=v["sample"],text=v["body"]+s["terminator"])
                                      for v in singles]))
    return rows


def translations(model,rows):
    """IDs rather than decoded/re-encoded strings keep the exact teacher path."""
    import torch

    out = [None]*len(rows)
    text = [r["original"] for r in rows]
    tok = model.tokenizer
    with torch.inference_mode():
        for indices,group in batches(text,batch_size=12):
            x = tok(group,padding=True,truncation=False,return_tensors="pt")
            if x["input_ids"].shape[1]>256:
                raise ValueError("unexpected source length")
            paths = model.net.generate(**x,do_sample=False,num_beams=1,max_new_tokens=96)
            for i,seq in zip(indices,paths.tolist(),strict=True):
                if seq[0]!=model.net.config.decoder_start_token_id:
                    raise ValueError("unexpected decoder start")
                if tok.eos_token_id in seq[1:]:
                    seq = seq[:seq.index(tok.eos_token_id,1)+1]
                if len(seq)<2 or len(seq)>97:
                    raise ValueError("invalid translation length")
                out[i] = seq
    return out


def overlaps(model,seq,item):
    import torch
    tok = model.tokenizer
    output = []
    ref = None
    ids = torch.tensor([seq],dtype=torch.long)
    with torch.inference_mode():
        for pos in range(0,len(item["choices"]),5):
            active = item["choices"][pos:pos+5]
            batch = [a["text"] for a in active]
            if ref is None:
                batch.insert(0,item["original"])
            x = tok(batch,padding=True,truncation=False,return_tensors="pt")
            dec = ids[:,:-1].expand(len(batch),-1)
            raw = model.net(**x,decoder_input_ids=dec,use_cache=False).logits
            probabilities = torch.softmax(raw,dim=-1)
            sqrt = torch.sqrt(probabilities)
            del raw,probabilities
            if ref is None:
                ref = sqrt[0].clone()
                sqrt = sqrt[1:]
            coef = torch.einsum("tv,ntv->nt",ref,sqrt).double().clamp_max(1)
            diff = (sqrt.argmax(dim=-1)!=ref.argmax(dim=-1)).sum(dim=1)
            selected = ids[:,1:].unsqueeze(-1)
            p = ref.gather(-1,selected[0]).squeeze(-1).double()
            q = sqrt.gather(-1,selected.expand(len(active),-1,1)).squeeze(-1).double()
            prev = torch.ones_like(q)
            prev[:,1:] = torch.cumprod(p*q,dim=1)[:,:-1]
            lower = torch.sum((1-coef)*prev,dim=1)
            # If float32 underflows on every shared output, mark as ineligible.
            zero = (coef<=0).any(dim=1)
            risk = -torch.log(coef.clamp_min(1e-300)).sum(dim=1)
            for v,loss,bad,disagree,bound in zip(active,risk.tolist(),zero.tolist(),diff.tolist(),
                                                lower.tolist(),strict=True):
                if not 0<=bound<=1+1e-5:
                    raise ArithmeticError("invalid path contribution")
                output.append(dict(doc=item["doc"],slot=item["slot"],idx=v["idx"],
                                   risk=loss,zero=bad,disagree=disagree,lower=bound))
    return output


def analyze(rows,root,lang,start,limit):
    pin = OPUS_DE if lang=="de" else OPUS_RU
    digest = load(HERE.parent/f"relation_payload/mt_{lang}_run.json")["weights_sha256"]
    path = root/f"en-{lang}"
    if fingerprint(path/"pytorch_model.bin")!=digest:
        raise ValueError("Marian weights differ")
    model = Translator(path,device="cpu")
    paths = translations(model,rows)
    t = time.process_time()
    output = []
    for i,(row,path) in enumerate(zip(rows,paths,strict=True)):
        output.extend(overlaps(model,path,row))
        if i%10==0:
            print(lang,i,len(output),round(time.process_time()-start,2),flush=True)
        if time.process_time()-start>=limit:
            raise TimeoutError("registered CPU allowance exhausted")
    return dict(model=pin,weights=digest,trajectories=len(paths),
                capped=sum(len(p)>=97 for p in paths),
                predictions=sum(len(p)-1 for p in paths),
                score_s=time.process_time()-t,items=output)


def run(root,src,out,limit):
    cpu,wall = time.process_time(),time.monotonic()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = jobs(material(src))
    meta = dict(versions={k:importlib.metadata.version(k) for k in ("torch","transformers","numpy")})
    for lang in ("de","ru"):
        start = time.process_time()
        meta[lang] = analyze(rows,root,lang,cpu,limit)
        meta[lang]["cpu_s"] = time.process_time()-start
        gc.collect()
    meta.update(cpu=time.process_time()-cpu,wall=time.monotonic()-wall)
    dump(out,meta)
    print("seconds",meta["cpu"],meta["wall"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","src","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--limit",type=float,default=900.)
    run(**vars(p.parse_args()))
