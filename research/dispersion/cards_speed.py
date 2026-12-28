"""C1 timing comparison. The K=1 and K=4 runs use the same total batch size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.dispersion.cards_eval import MODELS, load_outputs, verify_generation


def validate_run(single, four, model, rows, candidates):
    a, b = single["metadata"], four["metadata"]
    matched = ("examples", "batch", "device", "gpu", "torch", "transformers", "sources")
    if any(a[k] != b[k] for k in matched):
        raise ValueError("the two C1 runs need matching environment and batch size")
    if (a["examples"], a["variants"], b["variants"]) != (120, 1, 4):
        raise ValueError("expected C1 runs with one and four continuations")
    if len(rows) != 120 or len(candidates) != 480:
        raise ValueError("expected complete C1 generations")
    for r, v in zip(rows, candidates[::4], strict=True):
        if (
            r["id"] != v["id"] or r["prompt_ids"] != v["prompt_ids"]
            or r["variant"] != 0 or len(r["completion_ids"]) != 32
        ):
            raise ValueError("inconsistent K=1 prompts, order, or length")
    for run in (single, four):
        data = run["generators"][model]
        size = run["metadata"]["variants"] * 120
        if data["generated_tokens"] != size * 32 or len(data["batch_seconds"]) != size // a["batch"]:
            raise ValueError("bad C1 timing or generation count")


def summary(run, model):
    row = run["generators"][model]
    return {
        "generation_s": row["seconds"],
        "examples": run["metadata"]["examples"],
        "variants": run["metadata"]["variants"],
        "embedding_en_s": run["embedding"][model + "-completion"]["en"],
        "generated_tokens": row["generated_tokens"],
        "tokens_per_second": row["tokens_per_second"],
        "peak_allocated_mib": row["peak_allocated_mib"],
        "batch_seconds": row["batch_seconds"],
        "batch_median_s": float(np.median(row["batch_seconds"])),
        "batch_q95_s": float(np.quantile(row["batch_seconds"], 0.95)),
    }


def compare(single_root, four_root, h45_path):
    single, four = (
        json.loads((root / "cards.json").read_text()) for root in (single_root, four_root)
    )
    h45 = json.loads(h45_path.read_text())
    sources = load_outputs(four_root)
    verify_generation(sources, four)
    out = {
        "metadata_single": single["metadata"],
        "method": "Warm generation and EN feature wall time. Excludes model load, translation, and I/O.",
        "models": {},
    }
    for model in MODELS:
        rows = [json.loads(s) for s in (single_root / (model + ".jsonl")).read_text().splitlines()]
        validate_run(single, four, model, rows, sources[model])
        report = h45["models"][model]
        if report["generation"] != four["generators"][model]:
            raise ValueError("H4.5 timing belongs to another C1 run")
        blocks = h45["n_unique_source_lists"]
        if blocks != 10:
            raise ValueError("expected ten 12-element lists")
        a, b = summary(single, model), summary(four, model)
        ratio = b["generation_s"] / a["generation_s"]
        estimates = {}
        for label in ("h1", "gaps", "inversions", "trend", "dispersion", "h5"):
            profile = report["timing"][label]
            row = a if label == "h1" else b
            choose_ms = profile["selection"]["median_ms"]
            total = row["generation_s"] + row["embedding_en_s"] + blocks * choose_ms / 1000
            estimates[label] = {
                "variants": row["variants"],
                "selection_median_ms_per_list": choose_ms,
                "estimated_sender_s": total,
                "estimated_sender_over_k1_generation": total / a["generation_s"],
                "detection_median_ms_per_list_after_embedding": profile["detection"]["median_ms"],
            }
        out["models"][model] = {
            "k1": a,
            "k4": b,
            "observed_generation_ratio_k4_over_k1": ratio,
            "batch_median_ratio_k4_over_k1": b["batch_median_s"] / a["batch_median_s"],
            "estimated_total_from_components": estimates,
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--four", type=Path, required=True)
    parser.add_argument("--h45", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.single, args.four, args.h45)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, result in report["models"].items():
        print(name, "observed K4/K1", result["observed_generation_ratio_k4_over_k1"])
