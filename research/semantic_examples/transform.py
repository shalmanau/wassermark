"""One fixed CPU pass for each registered automated channel."""
from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import time

from research.rewriting.generate import Paraphraser, split
from wassermark.encoders import Translator, batches

from .blind import digest, dump, inputs


def transform_once(source: dict[str, list[str]], path: Path, *, paraphrase: bool) -> tuple[dict, dict]:
    """The editor receives no answer key, only a batch of unique sentences."""
    start = time.process_time()
    sentences = list(dict.fromkeys(t for chunks in source.values() for t in chunks))
    if paraphrase:
        editor = Paraphraser(path, "en")
        call = editor.transform
    else:
        editor = Translator(path)
        call = editor.translate
    cache = {}
    for j, (_, texts) in enumerate(batches(sentences, 8 if paraphrase else 16)):
        cache.update(zip(texts, call(texts), strict=True))
        if j % 4 == 3:
            print(path.name, len(cache), "CPU", round(time.process_time()-start, 2), flush=True)
    stats = dict(model=path.name, processed=len(sentences),
                 empty=sum(not s.strip() for s in cache.values()), cpu=time.process_time()-start)
    return {k:[cache[t] for t in row] for k, row in source.items()}, stats


def transform(ar: Path, fast: Path, models: Path, folder: Path):
    import torch

    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True, parents=True)
    results, _ = inputs((ar, fast))
    original = {key: split(row["text"]) for key, row in results.items()}
    text = {key: {"Clean": row["text"]} for key, row in results.items()}
    report = dict(ar=digest(ar), fast=digest(fast), models={},
                  libraries={k:version(k) for k in ("torch", "transformers", "sentencepiece")})
    for lang, model in (("PAWS", "paws-t5"), ("RU", "en-ru"), ("Back", "ru-en")):
        prepared = converted if lang == "Back" else original
        converted, meta = transform_once(prepared, models / model, paraphrase=lang == "PAWS")
        gc.collect()
        report["models"][lang] = meta
        for key in text:
            text[key][lang] = " ".join(converted[key])
        print(lang, meta, flush=True)
    report["text"] = dump(folder / "edited.json", text)
    dump(folder / "editor_meta.json", report)
    print("edited sha256", report["text"], flush=True)


def verify(ar: Path, fast: Path, folder: Path):
    meta = json.loads((folder / "editor_meta.json").read_text())
    for name, path in (("ar", ar), ("fast", fast), ("text", folder / "edited.json")):
        if digest(path) != meta[name]:
            raise ValueError(f"{name} changed after transformations were frozen")
    return json.loads((folder / "edited.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ar", "fast", "models", "folder"):
        parser.add_argument(name, type=Path)
    transform(**vars(parser.parse_args()))
