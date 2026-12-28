"""Masked S12r material, with control and three prespecified messages."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.rewriting.editorial import render
from wassermark.sentence_rate import RateSentenceBytes
from .common import dump, key, source


def packet(folder):
    folder.mkdir(exist_ok=True,parents=True)
    src,_ = source("faraday")
    p = RateSentenceBytes(key(2039)).prepare(src)
    examples = [("original",SimpleNamespace(text=p.render(0),changed=())),
                ("short",p.encode("парк")),
                ("raw",p.encode("парк".encode())),
                ("seven",p.encode(bytes.fromhex("00010203040500")))]
    order = np.random.default_rng(541287).permutation(len(examples))
    masked,lookup = [],[]
    for i,slot in enumerate(order):
        label,x = examples[slot]
        masked.append(dict(id=i,sentences=render(src,x) if x else []))
        lookup.append(dict(id=i,source=label,changed=len(x.changed) if x else None))
    path = folder/"quality.json"
    dump(path,masked)
    dump(folder/"lookup.json",lookup)
    print(sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    packet(p.parse_args().folder)
