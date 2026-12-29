"""One fixed, offline, single-thread OPUS-MT pass after the blind review."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .edit_blind import data, packet
from ..prose_context.prepare import OPUS_WEIGHTS
from wassermark.encoders import OPUS_DE, Translator, batches


def check(rows, grades):
    _, mapping = packet(rows)
    approved = {}
    if len(grades) != len(mapping):
        raise ValueError("Incomplete review")
    for g in grades:
        if len(g["grade"]) != 3 or set(g["grade"]) - set("01"):
            raise ValueError(g)
        pair = mapping[g["id"]]
        if pair in approved:
            raise ValueError(g["id"])
        approved[pair] = g["grade"]
    return approved


def transfer(records, model):
    import torch

    with (model/"pytorch_model.bin").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != OPUS_WEIGHTS:
            raise ValueError("Wrong translation model")
    inputs = list(dict.fromkeys(t for row in records for t in (row["a"],row["b"])))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mt = Translator(model)
    outputs = {}
    lengths = []
    with torch.inference_mode():
        for _, seq in batches(inputs, 4):
            ids = mt.tokenizer(seq, padding=True, truncation=False, return_tensors="pt")
            if ids.input_ids.shape[1] > 256:
                raise ValueError("Unexpected long source")
            out = mt.net.generate(**ids, do_sample=False, num_beams=1, max_new_tokens=128)
            lines = mt.tokenizer.batch_decode(out, skip_special_tokens=True)
            for x, y, tokens in zip(seq,lines,out.tolist(),strict=True):
                if not y.strip() or mt.tokenizer.eos_token_id not in tokens[1:]:
                    raise ValueError("Blank or unfinished translation")
                end = tokens[1:].index(mt.tokenizer.eos_token_id)+1
                if end >= 128:
                    raise ValueError("Length cap reached")
                outputs[x] = y.strip()
                lengths.append(end)
    return dict(model=OPUS_DE, weights=OPUS_WEIGHTS, batch=4, max_new_tokens=128,
                longest_actual=max(lengths), pairs=records, translations=outputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parser",type=Path)
    cli.add_argument("grades",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    rows = data(args.parser)
    ok = check(rows, json.loads(args.grades.read_text()))
    records = [dict(id=row["id"],model=row["model"],segment=i,a=row["original"][i],b=t,
                    grade=ok[row["label"],i]) for row in rows for i,t in enumerate(row["edits"])]
    result = transfer(records,args.model)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
