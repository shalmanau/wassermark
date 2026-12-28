"""Recompute the H2b calibration on a saved, clean 48-prompt CPU trace only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from research.diffusion.align import SEEDS, digest
from research.diffusion.controls import Mark, Trace, METHODS, calibrate

TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def run(root, tables, tokenizer):
    manifest = json.loads((root / "checkpoints/inputs.json").read_text())
    source = root / "sources.json"
    if digest(source) != manifest["sources"] or digest(tables) != manifest["tables"]:
        raise ValueError("Source or table differs from the original generation")
    if digest(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Expected the pinned GPT-2 BPE")
    tok = Tokenizer.from_file(str(tokenizer))
    ids = [r["prompt_ids"] for r in json.loads(source.read_text())["tune"]]
    if len(ids) != 48:
        raise ValueError("This audit expects all 48 development prompts")
    expected = hashlib.sha256(json.dumps([773, ids], sort_keys=True).encode()).hexdigest()
    path = root / "checkpoints/draw/trace-00000.npz"
    trace = Trace()
    with np.load(path, allow_pickle=False) as data:
        if str(data["_signature"]) != expected or int(data["steps"]) != 16:
            raise ValueError("Expected the clean trace on tuning prompts with seed 773")
        for j in range(16):
            trace.steps.append(tuple(torch.from_numpy(data[f"t{j}_{k}"]) for k in range(4)))
        if data["ids"].shape != (48, 32) or np.any(data["kl"]):
            raise ValueError("Expected unmarked MDLM continuations")
    positions = torch.cat([x[1] for x in trace.steps], dim=1)
    if not torch.equal(positions.sort(dim=-1).values, torch.arange(32).expand(48, -1)):
        raise ValueError("Missing or repeated commit position")
    with np.load(tables, allow_pickle=False) as f:
        fitted = dict(f)
    result = dict(trace_sha256=digest(path), source_sha256=manifest["sources"],
                  table_sha256=manifest["tables"], n_tune=48, tokens=32, calibration={})
    for key in SEEDS:
        for method in METHODS:
            mark = Mark(method, key, fitted, tok)
            info = calibrate(trace, mark)
            if info["states"] != 1536:
                raise ValueError("Wrong number of states")
            del info["seconds"]
            info["within_tolerance"] = abs(info["on_clean_states"]-.12) <= 1e-5
            result["calibration"][f"{method}-{key}"] = info
            print(method, key, round(info["delta"], 4), round(info["on_clean_states"], 7), flush=True)
            del mark
    result["all_reached"] = all(x["reached"] and x["within_tolerance"] for x in result["calibration"].values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tables", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    opt = p.parse_args()
    output = run(opt.run, opt.tables, opt.tokenizer)
    opt.out.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
