"""Prepare the 100 disjoint ASSET lists of H4.4. One CPU thread, local cache."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
import pyarrow.parquet as pq

from scripts.prepare_asset import SHA
from wassermark.encoders import MINILM, OPUS_DE, MiniEncoder, Translator, map_unique


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def source_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected ASSET validation SHA")
    table = pq.read_table(path, use_threads=False).to_pylist()
    chosen, seen = [], set()
    for i, row in enumerate(table):
        original, alternatives = row["original"], row["simplifications"][:4]
        strings = [normalized(s) for s in (original, *alternatives)]
        if i < 480:
            seen.update(strings)
        elif len(alternatives) == 4 and all(strings) and seen.isdisjoint(strings):
            chosen.append((i, original, alternatives))
            seen.update(strings)
        if len(chosen) == 1200:
            break
    if len(chosen) != 1200:
        raise ValueError("insufficient disjoint source rows")
    return chosen


def lexical(original, text):
    words = [Counter(re.findall(r"[^\W_]+", normalized(s))) for s in (original, text)]
    overlap = sum((words[0] & words[1]).values())
    f1 = 2 * overlap / (sum(words[0].values()) + sum(words[1].values()))
    digits = [Counter(re.findall(r"\d+", normalized(s))) for s in (original, text)]
    n = sum(digits[0].values())
    retained = sum((digits[0] & digits[1]).values()) / n if n else np.nan
    return f1, retained


def prepare(path, work, encoder, translator):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    work.mkdir(parents=True, exist_ok=True)
    rows = source_rows(path)
    ids = np.array([r[0] for r in rows]).reshape(100, 12)
    source = [r[1] for r in rows]
    texts = [s for _, _, options in rows for s in options]
    metrics = np.array([lexical(t, s) for _, t, options in rows for s in options])
    entries = {
        "ids": ids,
        "f1": metrics[:, 0].reshape(100, 12, 4),
        "numbers": metrics[:, 1].reshape(100, 12, 4),
    }
    manifest = {
        "source_sha": SHA,
        "n_rows": len(ids.ravel()),
        "first_id": int(ids.min()),
        "last_id": int(ids.max()),
        "unique_inputs": len(set(texts)),
        "model": MINILM,
        "translator": OPUS_DE,
        "threads": 1,
    }
    print(json.dumps(manifest), flush=True)
    cached = work / "translations.json"
    h = hashlib.sha256(json.dumps([texts, OPUS_DE, str(translator)]).encode()).hexdigest()
    if cached.exists():
        record = json.loads(cached.read_text())
        if record["digest"] != h:
            raise ValueError("cached translations belong to a different dataset or model")
    else:
        start = perf_counter()
        model = Translator(translator, device="cpu")
        translated = map_unique(
            texts, lambda batch: model.translate(batch, batch_size=32, max_new_tokens=96, beams=1)
        )
        record = {"digest": h, "de": translated, "seconds": perf_counter() - start}
        cached.write_text(json.dumps(record, ensure_ascii=False))
        del model
    manifest["translation_seconds"] = record["seconds"]
    manifest["empty_translations"] = sum(not s.strip() for s in record["de"])
    print("translation", manifest["translation_seconds"], flush=True)
    start = perf_counter()
    model = MiniEncoder(encoder, device="cpu")
    manifest["encoder_load_seconds"] = perf_counter() - start
    for name, items in (("en", texts), ("de", record["de"]), ("source", source)):
        start = perf_counter()
        x = np.asarray(map_unique(items, model.encode))
        shape = (100, 12, 384) if name == "source" else (100, 12, 4, 384)
        entries[name] = x.reshape(shape)
        if not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5):
            raise ValueError("expected unit-normalized embeddings")
        manifest[f"{name}_seconds"] = perf_counter() - start
        print(name, entries[name].shape, manifest[f"{name}_seconds"], flush=True)
    np.savez(work / "trend.npz", **entries)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--translator", type=Path)
    args = p.parse_args()
    prepare(args.asset, args.work, args.encoder or MINILM, args.translator or OPUS_DE)
