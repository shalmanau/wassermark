"""S24a. One CPU thread, T5 PAWS candidates with fixed, unique per-slot seeds."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import time

from research.rewriting.generate import Paraphraser
from wassermark.wordcode import words
from .drafts import HERE,collect,dump,fingerprint,load,spans
from .internal import material

PER_SLOT = 12


def seed(doc,j):
    return 624001+100*doc+j


def run(stage,model,root,folder):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    if root.is_file():
        examples = material(root)
        for doc in examples:
            doc["slots"] = spans(doc["text"])
    else:
        examples = collect(root)
    if stage=="rest" and not load(folder/"pilot_summary.json")["continue"]:
        raise ValueError("the first four drafts missed the gate")
    manifest = load(HERE.parent/"rewriting/weights.json")["paws-t5"]
    for path,metadata in manifest["files"].items():
        if fingerprint(model/path)!=metadata["sha256"]:
            raise ValueError(f"unregistered asset {path}")
    docs = [x for x in examples if x["stage"]==stage]
    start = time.monotonic()
    cpu = time.process_time()
    editor = Paraphraser(model,"en")
    known = {}
    if stage=="rest":
        for doc in load(folder/"pilot_paws.json")["documents"]:
            for slot in doc["slots"]:
                known[slot["body"]+slot["terminator"]] = slot["generated"]
    for doc in docs:
        for j,slot in enumerate(doc["slots"]):
            s = slot["body"]+slot["terminator"]
            if s in known:
                slot["generated"] = known[s]
                continue
            if not 5<=len(words(slot["body"]))<=40:
                slot["generated"] = []
                continue
            torch.manual_seed(seed(doc["id"],j))
            batch = editor.tok(["paraphrase: "+s],return_tensors="pt",truncation=False)
            with torch.inference_mode():
                output = editor.model.generate(
                    **batch,do_sample=True,num_beams=1,top_p=.95,top_k=50,temperature=.95,
                    encoder_no_repeat_ngram_size=6,num_return_sequences=PER_SLOT,
                    max_new_tokens=80)
            drafts = editor.tok.batch_decode(output,skip_special_tokens=True)
            generated = [dict(text=t,complete=bool((r==editor.tok.eos_token_id).any()))
                         for t,r in zip(drafts,output,strict=True)]
            known[s] = slot["generated"] = generated
            elapsed = time.monotonic()-start
            print(doc["id"],j,len(doc["slots"]),round(elapsed,2),round(time.process_time()-cpu,2),
                  flush=True)
    report = dict(documents=docs,stage=stage,editor=manifest["repo"],revision=manifest["revision"],
                  cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,
                  versions={p:importlib.metadata.version(p)
                            for p in ("torch","transformers","sentencepiece")})
    dump(folder/f"{stage}_paws.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","rest"))
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
