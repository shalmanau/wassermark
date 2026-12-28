"""H3.3: analytical and empirical nulls for fixed keys on AG News headlines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.stats import norm

from wassermark.evaluation import assert_disjoint_sources, rate

DATA_SHA = "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"
MODEL_SHA = "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"
EXPLICIT_KEYS = (42, 1729, 2026)


def clean(text):
    text = html.unescape(re.sub(r"(?<!&)#(\d+);", r"&#\1;", text))
    return " ".join(text.replace("\\", " ").split())


def select(csv_path: Path, classes, n, seed):
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("unexpected AG News train.csv digest")
    rng = np.random.default_rng(seed)
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    seen = set()
    groups = {c: [] for c in classes}
    rejected = {"too_short": 0, "shingle_overlap": 0}
    for idx in rng.permutation(len(rows)):
        label, name, description = rows[idx]
        label = int(label)
        if label not in groups or len(groups[label]) == n:
            continue
        name = re.sub(
            r"\s*\((?:Reuters|AP|AFP|Canadian Press|USATODAY\.com)\)$",
            "",
            clean(name),
            flags=re.IGNORECASE,
        )
        tokens = re.findall(r"[^\W_]+", name.casefold())
        if len(tokens) < 4:
            rejected["too_short"] += 1
            continue
        shingles = set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
        if not shingles.isdisjoint(seen):
            rejected["shingle_overlap"] += 1
            continue
        seen.update(shingles)
        groups[label].append((int(idx), name, clean(description)))
        if all(len(group) == n for group in groups.values()):
            break
    for group in groups.values():
        if len(group) < n:
            raise ValueError(f"only {len(group)} eligible rows for requested {n}")
        rng.shuffle(group)
    return groups, rejected


def embed(texts, model_dir, cache: Path):
    """Mean-pool single-text ONNX calls to avoid cross-document quantization."""
    model = model_dir / "onnx/model_quint8_avx2.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("unexpected MiniLM model digest")
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    h = hashlib.sha256(b"one-at-a-time-128")
    h.update(MODEL_SHA.encode())
    h.update(tok_path.read_bytes())
    h.update(ort.__version__.encode())
    h.update(json.dumps(texts, ensure_ascii=False).encode("utf-8"))
    digest = h.hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["digest"]) == digest:
                return data["embeddings"], digest
        raise ValueError("wrong cache contents, choose a new cache path")

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tok_path))
    tok.enable_truncation(max_length=128)
    tok.no_padding()
    rows = []
    start = time.perf_counter()
    for i, text in enumerate(texts):
        inp = tok.encode(text)
        inputs = {
            "input_ids": np.asarray([inp.ids], dtype=np.int64),
            "attention_mask": np.asarray([inp.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([inp.type_ids], dtype=np.int64),
        }
        x = session.run(None, inputs)[0][0].mean(axis=0)
        rows.append(x / np.linalg.norm(x))
        if (i + 1) % 1000 == 0:
            print(f"{i+1}/{len(texts)} in {time.perf_counter() - start:.1f}s", flush=True)
    embeddings = np.stack(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, embeddings=embeddings, digest=digest)
    return embeddings, digest


def evaluate(embeddings):
    rng = np.random.default_rng(314159)
    explicit = [np.random.default_rng(k).standard_normal(384) for k in EXPLICIT_KEYS]
    keys = np.column_stack([rng.standard_normal((384, 1024)), *explicit])
    scores = embeddings.astype(np.float64).reshape(2, 8095, 384) @ keys
    calibration = np.sort(scores[:, :3999], axis=1)
    results = {}
    gates = []
    for group, topic in enumerate(("sports", "business")):
        x = scores[group, 3999:]
        for alpha in (0.01, 0.001):
            rank = int(alpha * 4000)
            thresholds = {
                "analytic": norm.isf(alpha),
                "same": calibration[group, -rank],
                "other": calibration[1 - group, -rank],
            }
            row = {}
            for name, threshold in thresholds.items():
                counts = (x > threshold).sum(axis=0)
                data = counts[:1024] / len(x)
                row[name] = {
                    "mean": float(data.mean()),
                    "median": float(np.median(data)),
                    "q95": float(np.quantile(data, 0.95)),
                    "q99": float(np.quantile(data, 0.99)),
                    "by_seed": {
                        str(k): rate(counts[1024 + i], len(x))
                        for i, k in enumerate(EXPLICIT_KEYS)
                    },
                }
            results[f"{topic},alpha={alpha}"] = row
            if alpha == 0.01:
                p = row["analytic"]["q95"]
                gates.append(p > 0.02 and p - row["same"]["q95"] >= 0.005)
    return {"gate_h3_3": any(gates), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups, rejected = select(args.csv, (2, 3), 8095, 82179)
    rows = groups[2] + groups[3]
    assert_disjoint_sources(**{
        f"{c}_{name}": [r[0] for r in part]
        for c, group in groups.items()
        for name, part in (("calibration", group[:3999]), ("test", group[3999:]))
    })
    embeddings, digest = embed([r[1] for r in rows], args.model, args.cache)
    result = {
        "data": {"rows": len(rows), "rejected": rejected, "cache_digest": digest},
        **evaluate(embeddings),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["results"].values():
        for v in row.values():
            del v["by_seed"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
