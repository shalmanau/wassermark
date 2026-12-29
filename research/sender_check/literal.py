"""Independent direct decoding of all suffix overlaps in the certified byte case."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from research.joint_payload.negative import load
from research.sender_check.evaluate import ANSWERS, R4, require, verified
from wassermark.combined import CombinedKey
from wassermark.local_race import VOCAB
from wassermark.prose_payload import ProsePayload
from wassermark.wordcode import words

PRIMARY = "642fa6ce31d5ac7ac421899b5b68e74016b99cf092057e3823b24f0c91eac204"
SEED = 21003


def alphabet(tok):
    allowed = [{},{}]
    for token in range(VOCAB):
        raw = tok.decode([token],skip_special_tokens=False)
        prefix = int(raw.startswith(" "))
        terms = words(raw)
        if len(terms)!=1 or (" " if prefix else "")+terms[0]!=raw:
            continue
        if tok.encode(raw,add_special_tokens=False).ids==[token]:
            allowed[prefix][token]=terms[0]
    return allowed


def run(tok,out):
    base = verified(R4/"answers.json",ANSWERS)
    primary = verified(Path(__file__).with_name("r4_replace.json"),PRIMARY)
    good = [r for r in primary["records"] if r["arm"]=="8" and r["report"]
            and r["report"]["0.01"]["full"][0]==3]
    require(len(good)==1,"wrong number of certified bytes")
    matches = [r for r in base if all(r[k]==good[0][k] for k in ("model","question","arm"))]
    require(len(matches)==1,"ambiguous R4 row")
    row = matches[0]
    levels = [float(a) for a,g in good[0]["report"].items() if g["full"][0]==3]
    tokenizer = load(tok)
    reader = ProsePayload(tokenizer,CombinedKey.demo(row["key"]).prose)
    start = time.process_time()
    vocab = alphabet(tokenizer)
    orig = words(row["text"])
    ids = reader.local.ids(row["text"])
    random = np.random.default_rng(SEED)
    by_type = Counter()
    potential = 0
    elapsed = time.process_time()-start
    tic = time.process_time()
    for i,term in enumerate(orig):
        choices = vocab[int(i!=0)]
        original_prefix = reader.local.ids(" ".join(orig[:i+1]))
        require(ids[:len(original_prefix)]==original_prefix,"prefix changed")
        suffix = set(ids[len(original_prefix):])
        potential += len(choices)
        overlap = sorted(suffix.intersection(choices))
        fresh = sorted(choices.keys()-suffix)
        sample = random.choice(fresh,size=4,replace=False)
        for group,options in (("overlap",overlap),("sample",sample)):
            for code in options:
                test = " ".join(orig[:i]+[choices[code]]+orig[i+1:])
                hit = reader.detect(test,alpha=.01)
                require(hit.detected and hit.bits==8 and hit.value==row["value"]
                        and hit.p<=min(levels),"certificate violated by a supported substitution")
                by_type[group]+=1
    result=dict(primary=PRIMARY,seed=SEED,levels=levels,n_words=len(orig),
                allowed=list(map(len,vocab)),potential=potential,
                choices_include_unchanged=True,checked=by_type,elapsed=time.process_time()-tic,
                preparation=elapsed)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
