"""Encode only the first 480 English source sentences for H9a."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
import pyarrow.parquet as pq

from wassermark.encoders import MiniEncoder, MINILM

SOURCE_SHA = "c1a7c5589867ccdb9a3b2af55c9a4c1d732f795a32496db3afc2a1f2eec0ab0b"


def prepare(asset, cache, out, model):
    if hashlib.sha256(asset.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("use the pinned ASSET validation file")
    first = next(pq.ParquetFile(asset).iter_batches(batch_size=480, use_threads=False)).to_pylist()
    texts = json.loads(cache.with_suffix(".json").read_text())
    assert texts["en"] == [s for row in first for s in row["simplifications"][:4]]
    full = np.load(cache.with_suffix(".npz"), allow_pickle=False)["en"].reshape(-1, 384)
    cached = dict(zip(texts["en"], full, strict=True))
    originals = [row["original"] for row in first]
    net = MiniEncoder(model or MINILM, device="cpu")
    start = process_time()
    encoded = net.encode(originals)
    elapsed = process_time() - start
    common = [j for j, text in enumerate(originals) if text in cached]
    delta = max([float(np.linalg.norm(encoded[j] - cached[originals[j]])) for j in common] or [0.])
    if delta > 1e-4:
        raise ValueError("unexpected MiniLM mismatch on equal texts")
    for j in common:
        encoded[j] = cached[originals[j]]
    report = {
        "source_sha": SOURCE_SHA, "reference_count": len(encoded), "shared_count": len(common),
        "max_pre_cache_gap": delta, "cpu_seconds": elapsed,
        "embedding_sha256": hashlib.sha256(encoded.astype("<f4").tobytes()).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), encoded, allow_pickle=False)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path)
    prepare(**vars(p.parse_args()))
