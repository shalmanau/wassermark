"""Generate registered sentence-level views. Only the sender needs translation."""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import time

from wassermark.encoders import Translator, batches

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "sky": ("word_payload/sky.json", "ru", "0b6d3919a234c7fcc6ee29fbf87317cc03d66849257195ee0d266af27170ed1f"),
    "birds": ("transfer/birds.json", "ru", "a0de29e936dd2a03e3c8d045f543530eb4cf819ce4bcd9ad91500d0c5117d056"),
    "noise": ("transfer/noise.json", "en", "5ca7584cf4aacc400718e5a140cab38c0e8ce125d6b6c50fbcbceed330ce3bc4"),
}
WEIGHT_SHA = {
    "ru-en": "535450eb5613f3cc912f9ca3e54cfef6c14d201b319c24a88faf776a65538b5d",
    "en-ru": "d15fa58c6bc3efd3629c1b6b86d9aa6d15d2751a4620aa4cdd7eed7b5cbe583b",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(name):
    rel, language, signature = INPUTS[name]
    if sha(ROOT / rel) != signature:
        raise ValueError(f"{name} contents differ from the registration")
    raw = json.loads((ROOT / rel).read_text())
    text = [list(dict.fromkeys(" ".join(parts) for parts in product(*s))) for s in raw]
    return text, language


def translated(groups, path, direction):
    if sha(path / "pytorch_model.bin") != WEIGHT_SHA[direction]:
        raise ValueError(f"Different {direction} weights")
    start = time.process_time()
    model = Translator(path)
    load = time.process_time() - start
    texts = list(dict.fromkeys(t for row in groups for t in row))
    cache = {}
    start = time.process_time()
    for j, (_, chunk) in enumerate(batches(texts, 16)):
        output = model.translate(chunk, batch_size=16, max_new_tokens=96, beams=1)
        cache.update(zip(chunk, output, strict=True))
        if not j % 8:
            print(direction, len(cache), len(texts), time.process_time() - start, flush=True)
    metadata = dict(
        direction=direction, sha256=WEIGHT_SHA[direction], load_cpu_s=load,
        cpu_s=time.process_time() - start, n_inputs=len(texts),
        n_outputs=len(set(cache.values())), empty=sum(not s.strip() for s in cache.values())
    )
    return [[cache[t] for t in row] for row in groups], metadata


def run(models: Path, name: str, output: Path):
    import torch

    torch.set_num_threads(1)
    groups, lang = source(name)
    ordering = ("ru-en", "en-ru") if lang == "ru" else ("en-ru", "ru-en")
    output.mkdir(exist_ok=True, parents=True)
    report = dict(sha256=INPUTS[name][2], name=name,
                  versions={p:version(p) for p in ("torch", "transformers", "sentencepiece")})
    data = {"A": groups}
    for target, direction in zip("BC", ordering, strict=True):
        groups, metadata = translated(groups, models/direction, direction)
        gc.collect()
        report[target] = metadata
        data[target] = groups
        path = output / f"{name}-{target}.json"
        path.write_text(json.dumps(data, ensure_ascii=False))
        report[target]["data_digest"] = sha(path)
        print(target, metadata, flush=True)
    (output / f"{name}-manifest.json").write_text(json.dumps(report,indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("name", choices=INPUTS)
    args = ap.parse_args()
    run(args.models, args.name, args.output)
