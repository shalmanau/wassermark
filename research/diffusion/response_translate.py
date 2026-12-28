"""One private Marian pass for H2d, restricted to the clean tuning trace."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.diffusion.replay_trace import TOKENIZER_SHA
from wassermark.encoders import OPUS_DE, Translator

MT_SHA = "da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd"


def inputs(root, tokenizer, calibration=None):
    frozen = json.loads((calibration or Path(__file__).with_name("trace_calibration.json")).read_text())
    path = root / "checkpoints/draw/trace-00000.npz"
    source = root / "sources.json"
    if digest(path) != frozen["trace_sha256"] or digest(source) != frozen["source_sha256"]:
        raise ValueError("This run must match the preregistered clean CPU trace")
    if digest(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Wrong tokenizer")
    with np.load(path, allow_pickle=False) as trace:
        if trace["ids"].shape != (48, 32) or np.any(trace["kl"]):
            raise ValueError("Expected 48 unmarked continuations")
        ids = trace["ids"].tolist()
    tok = Tokenizer.from_file(str(tokenizer))
    texts = [tok.decode(row) for row in ids]
    sources = [r["source"] for r in json.loads(source.read_text())["tune"]]
    if len(set(sources)) != 48:
        raise ValueError("Repeated tuning source")
    return frozen, path, tok, sources, texts


def main(args):
    if args.out.exists():
        raise FileExistsError("Reuse the saved translations or choose a separate private folder")
    frozen, _, _, sources, texts = inputs(args.run, args.tokenizer, args.calibration)
    if digest(args.model / "pytorch_model.bin") != MT_SHA:
        raise ValueError("Use the pinned OPUS-MT model")
    t0 = time.perf_counter()
    mt = Translator(args.model, device="cpu", half=False)
    t1 = time.perf_counter()
    translated = mt.translate(texts, batch_size=48, max_new_tokens=96, beams=1)
    elapsed = time.perf_counter() - t1
    meta = dict(trace_sha256=frozen["trace_sha256"], model=OPUS_DE, model_sha256=MT_SHA,
                load_seconds=t1-t0, translation_seconds=elapsed, device="cpu", batch=48,
                packages={name: importlib.metadata.version(name) for name in
                          ("transformers", "sacremoses", "sentencepiece", "torch", "tokenizers")})
    rows = [dict(source=s, en=x, de=y) for s, x, y in zip(sources, texts, translated, strict=True)]
    tmp = args.out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(meta=meta, rows=rows), ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(args.out)
    print("Translated", len(rows), "tuning texts in", round(elapsed, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, help="Local clean replay manifest for an independent replication")
    for name in ("run", "tokenizer", "model", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    main(p.parse_args())
