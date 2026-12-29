"""S19 Marian control. Sentence boundaries are passed to MT only, not to the reader."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from wassermark.encoders import OPUS_DE, OPUS_RU, Translator
from .tasks import HERE, cases

MODELS = {"ru": OPUS_RU, "de": OPUS_DE}


def run(lang,path):
    import torch
    import transformers

    torch.set_num_threads(1)
    start = time.perf_counter()
    model = Translator(path or MODELS[lang],device="cpu")
    all_inputs = [re.split(r"(?<=[.!?])\s+",row["text"]) for row in cases()]
    unique = list(dict.fromkeys(text for doc in all_inputs for text in doc))
    batches = model.translate(unique,batch_size=16,max_new_tokens=96,beams=1)
    lookup = dict(zip(unique,batches,strict=True))
    results = [{"id":i,"text":" ".join(lookup[s] for s in doc)}
               for i,doc in enumerate(all_inputs)]
    raw = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results).encode()
    report = dict(lang=lang,model=MODELS[lang],torch=torch.__version__,transformers=transformers.__version__,
                  unique=len(unique),sentences=sum(map(len,all_inputs)),batch=16,beams=1,tokens=96,
                  device="cpu",threads=1,elapsed_s=time.perf_counter()-start,
                  sha256=hashlib.sha256(raw).hexdigest())
    if path:
        report["weights_sha256"] = hashlib.sha256()
        with (path/"pytorch_model.bin").open("rb") as f:
            while block:=f.read(1024**2):
                report["weights_sha256"].update(block)
        report["weights_sha256"] = report["weights_sha256"].hexdigest()
    (HERE/f"mt_{lang}.jsonl").write_bytes(raw)
    (HERE/f"mt_{lang}_run.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang",choices=MODELS)
    p.add_argument("path",type=Path,nargs="?")
    args = p.parse_args()
    run(args.lang,args.path)
