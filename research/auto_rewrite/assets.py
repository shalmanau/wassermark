"""Download pinned public research assets, validating before loading anything."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import urllib.request

from .drafts import HERE,load,fingerprint


def manifest(engine):
    if engine=="mask":
        return load(HERE/"mask.json")
    if engine=="nli":
        s = load(HERE/"nli.json")
        repo = s["model"]
        hashes = s["files"]
    elif engine=="paws":
        s = load(HERE.parent/"rewriting/weights.json")["paws-t5"]
        repo = s["repo"]
        hashes = {p:v["sha256"] for p,v in s["files"].items()}
    else:
        raise ValueError("unknown model")
    base = f"https://huggingface.co/{repo}/resolve/{s['revision']}/"
    return {p:dict(url=base+p,sha256=v) for p,v in hashes.items()}


def run(engine,folder):
    for name,item in manifest(engine).items():
        target = folder/name
        if target.is_file() and fingerprint(target)==item["sha256"]:
            continue
        target.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp)/"progress"
            urllib.request.urlretrieve(item["url"],part)
            if fingerprint(part)!=item["sha256"]:
                raise ValueError(f"{name} digest differs")
            part.replace(target)
        print(name,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",choices=("nli","paws","mask"))
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
