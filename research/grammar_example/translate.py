"""One fixed greedy translation per available S30 exercise, both directions."""
from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path

from research.bilingual_prose.prepare import translated
from .pilot import HERE, fixed_file


def translate(models):
    import torch

    torch.set_num_threads(1)
    examples=json.loads((HERE/"examples.json").read_bytes())[:24]
    chosen={str(r["id"]):r["examples"]["best"] for r in examples if r["examples"]["best"]}
    outputs,report={},{}
    for direction in ("en-ru","ru-en"):
        texts=[r[direction[:2]] for r in chosen.values()]
        [back],info=translated([texts],models/direction,direction)
        gc.collect()
        report[direction]=info
        outputs[direction]=dict(zip(chosen,back,strict=True))
    fixed_file(HERE/"translations.json",outputs)
    report["versions"]={p:version(p) for p in ("torch","transformers","sentencepiece")}
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("models",type=Path)
    translate(args.parse_args().models)
