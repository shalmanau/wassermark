"""Make a masked packet of full texts before inspecting the independent grades."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.rewriting.editorial import render
from .common import SEEDS, dump, key, random_cases, reader, source


def packet(folder):
    folder.mkdir(exist_ok=True,parents=True)
    src,_ = source("faraday")
    examples = []
    plain = reader("A",key(SEEDS[0])).prepare(src).render(0)
    examples.append(("original",SimpleNamespace(text=plain,changed=())))
    for seed in SEEDS:
        value = random_cases(len(src),32,seed)[0]
        out = reader("A",key(seed)).encode(src,value,bits=32)
        examples.append((str(seed),out))
    path = folder/"quality.json"
    order = np.random.default_rng(541245).permutation(len(examples))
    masked,lookup = [],[]
    for i,slot in enumerate(order):
        label,x = examples[slot]
        if x is None:
            rows = []
        else:
            rows = render(src,x)
        masked.append(dict(id=i,sentences=rows))
        lookup.append(dict(id=i,source=label,changed=len(x.changed) if x else None))
    dump(path,masked)
    dump(folder/"lookup.json",lookup)
    print(sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    packet(p.parse_args().folder)
