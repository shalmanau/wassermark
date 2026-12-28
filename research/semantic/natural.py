"""H1d. Fixed-input unmarked lists from Dolly and Alpaca with natural order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

from geometry import factor, inv_count
from prepare import MiniLM, build, norm
from wassermark.evaluation import rate
from wassermark.semantic import detect_order, inversion_pvalue, order_key


DIGESTS = {
    "dolly.jsonl": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    "alpaca.parquet": "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073",
}


def rows(data, name):
    file = data / "lists" / ("dolly.jsonl" if name == "dolly" else "alpaca.parquet")
    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGESTS[file.name]:
        raise ValueError(f"Different source file {file}")
    if name == "dolly":
        with file.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["response"]
    else:
        yield from pq.read_table(file, columns=["output"], use_threads=False)["output"].to_pylist()


def select(data, name):
    pattern = re.compile(r"^(\d+)[.)]\s+(.+)$")
    groups = []
    seen = set()
    for doc, text in enumerate(rows(data, name)):
        block = []
        for line in text.splitlines():
            if not line.strip():
                continue
            match = pattern.match(line.strip())
            if not match:
                block = []
                continue
            index = int(match[1])
            if index == 1:
                block = []
            if index != len(block) + 1:
                block = []
                continue
            block.append(match[2].strip())
            if len(block) == 8:
                names = tuple(map(norm, block))
                if len(set(names)) == 8 and all(names) and names not in seen:
                    groups.append((doc, block))
                    seen.add(names)
                    break
                block = []
        if len(groups) == 200:
            break
    return groups


def evaluate(items):
    n = 8
    cdf = np.array([inversion_pvalue(n, d) for d in range(n * (n - 1) // 2 + 1)])
    output = {"lists": len(items), "n": n, "directions_per_list": 10_000}
    rng = np.random.default_rng(12871)
    masks = {alpha: int(np.max(np.flatnonzero(cdf <= alpha))) for alpha in (0.01, 0.001)}
    output["discrete_levels"] = {alpha: float(cdf[d]) for alpha, d in masks.items()}
    for q in (0, 1):
        results = []
        rejected = 0
        for x in items:
            parts = factor(x, q)
            if parts is None:
                rejected += 1
                results.append([0.0] * len(masks))
                continue
            a, _ = parts
            ref = a @ rng.standard_normal((a.shape[1], 10_000))
            counts = inv_count(ref)
            results.append([float(np.mean(counts <= d)) for d in masks.values()])
        stats = {"invalid": rejected}
        for j, alpha in enumerate(masks):
            fprs = np.array(results)[:, j]
            stats[alpha] = {
                "mean_by_list": float(fprs.mean()),
                "p95_by_list": float(np.quantile(fprs, 0.95)),
                "max_by_list": float(fprs.max()),
            }
        fixed = {}
        for seed in (2027, 2039, 2053):
            g = order_key(seed, items.shape[-1])
            p = np.array([detect_order(x, g, whiten=bool(q)).pvalue for x in items])
            fixed[seed] = {a: rate((p <= a).sum(), len(items)) for a in masks}
        stats["fixed"] = fixed
        output["whiten" if q else "raw"] = stats
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = MiniLM(args.model)
    output = {}
    for name in ("dolly", "alpaca"):
        documents = select(args.data, name)
        lines = [
            (f"{doc}-{i}", {"en": text})
            for doc, block in documents for i, text in enumerate(block)
        ]
        dest = args.cache / name
        build(model, lines, dest)
        vectors = np.load(dest / "en.npy", allow_pickle=False).reshape(-1, 8, 384)
        output[name] = evaluate(vectors)
        output[name]["input"] = json.loads((dest / "manifest.json").read_text())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
