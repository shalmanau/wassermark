"""Reconstruct the first twelve S22b2 paths, keeping text and probabilities private."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.clock_race.frozen import versions
from research.visible_race.adapt import neutral,SEED
from research.visible_race.screen import check
from research.walsh_clock.replay import decode_prefix,inputs
from wassermark.prose_generate import vocabulary


TAGS = ("clean","forced","delete")
SLICES = (128,256)
SOURCES = ("ar","fast","long")
REPEATS = 4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(tok,i,group,repeat):
    select,edit,_ = [np.random.default_rng(s) for s in np.random.SeedSequence(
        [SEED,i,repeat]).spawn(3)]
    public,parts,_,catalog,_ = neutral(tok,group,select)
    field = []
    addresses = set()
    for pos,events in catalog.items():
        a = events[0][0][0]
        check(a not in addresses and {k[0] for k,_ in events}=={a},"shared race address")
        addresses.add(a)
        winner, = [int(e[1]) for e,z in events if z.won]
        probabilities = [(int(e[1]),z.q) for e,z in events]
        check(abs(math.fsum(q for _,q in probabilities)-1.)<2.e-12,"probabilities")
        field.append(dict(position=pos,address=a,winner=winner,p=probabilities))
    views = {}
    for length in SLICES:
        raw,_ = decode_prefix(tok,parts,length)
        base,_,_,removed,forced,_ = versions(tok,raw,edit)
        check(len(public.ids(base))!=len(public.ids(forced)),"forced change")
        for tag,text in zip(TAGS,(base,forced,removed),strict=True):
            views[f"{length}-{tag}"] = public.ids(text)
    return dict(name=SOURCES[i],index=i,repeat=repeat,field=field,views=views)


def run(tokenizer,trace,extended,folder):
    sources,hashes = inputs(tokenizer,trace,extended)
    tok = vocabulary(tokenizer)
    folder.mkdir(exist_ok=True,parents=True)
    records = {}
    for i,(name,group) in enumerate(sources):
        check(SOURCES[i]==name,"source order")
        for j in range(REPEATS):
            result = rows(tok,i,group,j)
            path = folder/f"{name}-{j}.json"
            path.write_text(json.dumps(result,allow_nan=False)+"\n")
            records[path.name] = digest(path)
        print(name,flush=True)
    (folder/"manifest.json").write_text(json.dumps(dict(inputs=hashes,records=records,seed=SEED),
                                                  indent=2)+"\n")


def items(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    for name in SOURCES:
        for i in range(REPEATS):
            p = folder/f"{name}-{i}.json"
            check(digest(p)==manifest["records"][p.name],"history changed")
            yield p.stem,json.loads(p.read_bytes())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","trace","extended","folder"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
