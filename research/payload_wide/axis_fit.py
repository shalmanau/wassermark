"""S4b: common CorrCA directions learned away from the pilot inputs."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import eigh

from research.assignment.prepare import allowed
from research.diffusion.align import digest, OPUS_SHA256
from research.prose_token.fit import DATA
from research.semantic.prepare import m30k
from wassermark.minilm import MiniLM
from .pilot import HERE
from .reserve import hashes

BEGIN, END = 200000, 202048


def validation_hashes(corpus):
    names = set()
    for _, row in m30k(corpus, "val"):
        for t in row.values():
            names.update(hashes(t))
    for k in range(1, 6):
        path = corpus / f"multi30k/data/task2/raw/val.{k}.en.gz"
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                names.update(hashes(line))
    return names


def pairs(path, lang, occupied):
    expected = OPUS_SHA256 if lang == "de" else DATA
    if digest(path) != expected:
        raise ValueError(f"{lang}: wrong OPUS revision")
    source = pq.ParquetFile(path)
    out = []
    pos = 0
    for j in range(source.num_row_groups):
        count = source.metadata.row_group(j).num_rows
        begin, end = max(BEGIN, pos), min(END, pos + count)
        if begin < end:
            rows = source.read_row_group(j, use_threads=False).slice(begin - pos, end - begin)
            for i, row in enumerate(rows.to_pylist(), begin):
                x = row["translation"]["en"].strip()
                y = row["translation"][lang].strip()
                if not allowed(x, y, set()):
                    continue
                a, b = hashes(x), hashes(y)
                if not a.isdisjoint(b) or not (a | b).isdisjoint(occupied):
                    continue
                occupied.update(a | b)
                out.append((i, x, y))
        pos += count
        if pos >= END:
            break
    return out


def axis(x, y=None):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0)
    if y is None:
        a, b = x.T @ x / len(x), None
    else:
        y = np.asarray(y, dtype=np.float64)
        y = y - y.mean(0)
        a = (x.T @ y + y.T @ x) / (2 * len(x))
        b = (x.T @ x + y.T @ y) / (2 * len(x))
        b += np.eye(x.shape[1]) * (.1 * np.trace(b) / x.shape[1])
    last = x.shape[1] - 1
    vals, vectors = eigh(a, b, subset_by_index=[last-1, last], check_finite=True)
    vector = vectors[:, -1]
    vector *= np.sign(vector[np.argmax(np.abs(vector))]) / np.linalg.norm(vector)
    return vector, vals


def fit(rows, lang, model, directory):
    tag = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    path = directory / f"axis-{lang}-{tag}.npy"
    if path.exists():
        a = np.load(path, allow_pickle=False)
    else:
        a = np.empty((len(rows), 2, 384), dtype=np.float32)
        for k, (_, x, y) in enumerate(rows):
            a[k] = model.encode(x), model.encode(y)
            if (k + 1) % 512 == 0:
                print(lang, k + 1, "/", len(rows), flush=True)
        np.save(path, a, allow_pickle=False)
    if a.shape != (len(rows), 2, 384) or not np.isfinite(a).all():
        raise ValueError("invalid fit vectors")
    g, vals = axis(a[:, 0], a[:, 1])
    p, pe = axis(a[:, 0])
    return {"n": len(rows), "text_sha256": tag, "axis": g.tolist(),
            "eigenvalues": vals.tolist(), "pca": p.tolist(), "pca_eigenvalues": pe.tolist()}


def build_hashes(corpus, de, ru):
    known = validation_hashes(corpus)
    occupied = known.copy()
    by_lang = {"de": pairs(de, "de", occupied), "ru": pairs(ru, "ru", occupied)}
    raw = b"".join(sorted(occupied - known))
    return by_lang, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "de", "ru", "model", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    by_lang, raw = build_hashes(args.corpus, args.de, args.ru)
    print("fit counts", {k: len(v) for k, v in by_lang.items()}, flush=True)
    (args.directory / "fit_hashes.bin").write_bytes(raw)
    model = MiniLM(args.model)
    out = dict(begin=BEGIN, end=END, fit_hashes_sha256=hashlib.sha256(raw).hexdigest())
    for lang, rows in by_lang.items():
        out[lang] = fit(rows, lang, model, args.directory)
    (HERE / "axes.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print("fit completed", flush=True)


if __name__ == "__main__":
    main()
