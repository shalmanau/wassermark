"""S19b. CPU access screen before the held-out editor prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from research.relation_payload.translate import MODELS
from wassermark.encoders import Translator
from wassermark.relation_picnic import JointGame
from .tasks import HERE,cases


def run(lang,path):
    import torch
    import transformers

    torch.set_num_threads(1)
    source = cases(True)
    started = time.perf_counter()
    model = Translator(path or MODELS[lang],device="cpu")
    docs = [re.split(r"(?<=[.!?])\s+",row["text"]) for row in source]
    unique = list(dict.fromkeys(t for doc in docs for t in doc))
    values = model.translate(unique,batch_size=16,max_new_tokens=96,beams=1)
    lookup = dict(zip(unique,values,strict=True))
    seconds = time.perf_counter()-started
    results = []
    for doc,case in zip(docs,source,strict=True):
        text = " ".join(lookup[s] for s in doc)
        hit = JointGame(case["seed"]).decode(text)
        result = "outside" if not hit.detected else "correct" if hit.data==case["data"] else "wrong"
        results.append(dict(id=case["id"],theme=case["theme"],result=result,text=text))
    meta = dict(lang=lang,model=MODELS[lang],torch=torch.__version__,transformers=transformers.__version__,
                unique=len(unique),sentences=sum(map(len,docs)),batch=16,beams=1,tokens=96,
                elapsed_s=seconds)
    if path:
        with (path/"pytorch_model.bin").open("rb") as f:
            meta["weights_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    good = sum(r["theme"]=="picnic" and r["result"]=="correct" for r in results)
    passed = good>=3 and all(r["result"]!="wrong" for r in results)
    print(lang,good,passed,flush=True)
    (HERE/f"pilot_{lang}.json").write_text(json.dumps(dict(info=meta,rows=results,passed=passed),
                                                        indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang",choices=MODELS)
    p.add_argument("path",type=Path,nargs="?")
    args = p.parse_args()
    run(args.lang,args.path)
