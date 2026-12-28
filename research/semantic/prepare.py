"""Build deduplicated order benchmarks and per-item MiniLM caches outside Git.

Each sentence is encoded alone. Dynamic ONNX quantization can otherwise make
the representation depend on a batch and thereby on order or deletion.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np


def norm(text):
    return re.sub(r"\W+", "", text.casefold())


def m30k(root, split):
    t1 = root / "multi30k/data/task1"
    t2 = root / "multi30k/data/task2"
    ids = (t1 / f"image_splits/{split}.txt").read_text().splitlines()
    if ids != (t2 / f"image_splits/{split}_images.txt").read_text().splitlines():
        raise ValueError("Task 1 and Task 2 image order differs")

    def read(base, lang):
        with gzip.open(base / f"raw/{split}.{lang}.gz", "rt", encoding="utf-8") as file:
            return [line.strip() for line in file]

    texts = [read(t1, lang) for lang in ("en", "de", "fr")]
    alts = [read(t2, f"{i}.en") for i in range(1, 6)]
    for image_id, en, de, fr, *rest in zip(ids, *texts, *alts, strict=True):
        if en not in rest:
            raise ValueError(f"Image caption mismatch at {image_id}")
        other = next((s for s in rest if norm(s) != norm(en)), "")
        yield image_id, {"en": en, "de": de, "fr": fr, "alt": other}


def paws(root):
    import pyarrow.parquet as pq

    path = root / "paws/train.parquet"
    expected = "0de6e8a4ba4bd88ee79c883349d112ec1ca85cda78726b59c215fab5849e49f3"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected PAWS-X train file")
    for row in pq.read_table(path, use_threads=False).to_pylist():
        if row["label"] == 1:
            yield str(row["id"]), {"en": row["sentence1"], "para": row["sentence2"]}


def unique(rows, reject=()):
    seen = set()
    seen_ids = set()
    for source, output in [(reject, False), (rows, True)]:
        for row_id, texts in source:
            names = {norm(text) for text in texts.values()}
            reject_row = (
                not all(names) or len(names) != len(texts)
                or row_id in seen_ids or not names.isdisjoint(seen)
            )
            if reject_row and output:
                continue
            seen_ids.add(row_id)
            seen.update(names)
            if output:
                yield row_id, texts


def load(root, dataset):
    if dataset == "pilot":
        return list(unique(m30k(root, "val")))
    if dataset == "multi30k":
        return list(unique(m30k(root, "train"), reject=m30k(root, "val")))
    if dataset == "paws":
        return list(unique(paws(root)))
    raise ValueError(dataset)


class MiniLM:
    """One deterministic mean-pooled, L2-normalized vector per input."""

    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx = path / "onnx/model_quint8_avx2.onnx"
        tokenizer = path / "tokenizer.json"
        files = {
            onnx: "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
            tokenizer: "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
        }
        for file, digest in files.items():
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected model artifact {file}")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(onnx), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, text):
        tokens = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        vector = hidden[0].mean(axis=0)
        return vector / np.linalg.norm(vector)


def build(model, rows, out):
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "n": len(rows),
        "inputs_sha256": hashlib.sha256(
            json.dumps(rows, ensure_ascii=False).encode()
        ).hexdigest(),
    }
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError(f"Input mismatch in {out}. Use a new directory.")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    print(out.name, metadata, flush=True)
    for field in rows[0][1]:
        path = out / f"{field}.npy"
        if path.exists():
            continue
        chunk_dir = out / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        chunks = []
        start = time.perf_counter()
        for i in range(0, len(rows), 512):
            chunk = chunk_dir / f"{field}-{i}.npy"
            if not chunk.exists():
                block = rows[i:i + 512]
                values = np.stack([model.encode(x[field]) for _, x in block])
                with chunk.with_suffix(".tmp").open("wb") as file:
                    np.save(file, values, allow_pickle=False)
                chunk.with_suffix(".tmp").replace(chunk)
            chunks.append(np.load(chunk, allow_pickle=False))
            if i % 4096 == 0:
                print(f"{field} at {i + len(chunks[-1])} in {time.perf_counter()-start:.1f}s", flush=True)
        data = np.concatenate(chunks)
        if data.shape != (len(rows), 384) or not np.isfinite(data).all():
            raise ValueError("Invalid embeddings")
        with path.with_suffix(".tmp").open("wb") as file:
            np.save(file, data, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
        print(f"{field} complete in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("dataset", nargs="+", choices=["pilot", "multi30k", "paws"])
    args = parser.parse_args()
    encoder = MiniLM(args.model)
    for name in args.dataset:
        build(encoder, load(args.data, name), args.cache / name)
