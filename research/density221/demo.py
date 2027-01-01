"""A fixed two-byte illustration on a provided text with no external graph."""

import argparse
from pathlib import Path
import time
import json
from research.landmark214.live import load, transform, prefetch
from research.landmark214.walks import next_parts
from research.landmark214.graph import Multi
from wassermark.meaning_editor import Editor
from wassermark.meaning_native import propose, prepare, preserve_speech, safe_bank
from .generate import lattice
from .code import deliver, read


def produce(editor, text, F, workers):
    raw = propose(editor, text)
    bank = preserve_speech(
        text, safe_bank(text, prepare(text, [e for src in raw.values() for e in src]))
    )
    return lattice(text, bank, F, workers)


def run(model, tokenizer, editor, source, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    if any((out / f"{name}.txt").exists() for name in ("marked", "mixed", "all")):
        raise FileExistsError(
            "Use an empty output directory to avoid mixing experiments."
        )
    start = time.perf_counter()
    F = load(model, tokenizer, workers)
    s = source.read_text(encoding="utf-8-sig")
    doc = produce(Editor(editor, threads=1), s, F, workers)
    reader = Multi(F, 9, "cycle")
    text, log = deliver(doc, reader, 16, 0x6869)
    print(
        json.dumps(
            dict(
                **log,
                calls=F.cache_info().misses,
                seconds=round(time.perf_counter() - start, 2),
            )
        ),
        flush=True,
    )
    if text is None:
        print("No record produced. No sample files were written.")
        raise SystemExit(2)
    (out / "marked.txt").write_text(text)
    for mode in ("mixed", "all"):
        t = transform(text, F, mode)
        (out / (mode + ".txt")).write_text(t)
        start = time.perf_counter()
        other = load(model, tokenizer, workers)
        prefetch(next_parts(t), other, workers, 9)
        v = read(t, Multi(other, 9, "cycle"), 16)
        print(
            mode,
            v,
            other.cache_info().misses,
            round(time.perf_counter() - start, 1),
            flush=True,
        )
        assert v == 0x6869


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "tokenizer", "editor", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
