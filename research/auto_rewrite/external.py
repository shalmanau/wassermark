"""S24-G. Frozen S24b editor applied to new questions from two generators."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np

from .drafts import HERE, dump, load
from .internal import compact, material
from .masked import availability_table, generate
from .mask_eval import judge_grid


def prepare(folder):
    source = folder/"source/drafts.jsonl"
    docs = material(source if source.exists() else HERE/"external_sources.jsonl")
    if len(docs)!=24 or [r["id"] for r in docs]!=list(range(24)):
        raise ValueError("unexpected source IDs")
    proposed,t = generate(folder/"mask",docs)
    compact(folder/"external_mask.jsonl",proposed)
    before = availability_table(proposed)
    dump(folder/"external_mask_counts.json",dict(time=t,rows=before))
    print("prepared",t,flush=True)
    del proposed
    gc.collect()


def check(folder):
    docs = material(folder/"external_mask.jsonl")
    before = load(folder/"external_mask_counts.json")
    info = judge_grid(docs,folder/"nli")
    print("nli",info,flush=True)
    compact(HERE/"external_masked.jsonl",docs)
    after = availability_table(docs,field="eligible")
    dump(HERE/"external_counts.json",dict(before=before,nli=info,after=after))


def key(seed):
    return np.random.default_rng([624421,seed]).bytes(44)


def payload(j,b):
    v = int(np.random.default_rng([624447,j]).integers(65536))
    return v & ((1<<b)-1) if b else None


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("prepare","check","all"))
    args = p.parse_args()
    if args.mode in ("prepare","all"):
        prepare(args.folder)
    if args.mode in ("check","all"):
        check(args.folder)
