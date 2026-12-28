"""Point-query CPU timing for the P3 text-only and source-aided readers after MiniLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from research.prose_choice.choice import read_text
from research.prose_choice.pilot import load


def timing(root: Path):
    texts, vectors, _ = load(root, "en")
    lookup = dict(zip(texts.ravel(), vectors.reshape(-1, vectors.shape[-1]), strict=True))

    class Cached:
        @staticmethod
        def encode(t):
            return np.stack([lookup[text] for text in t])

    measurements = {}
    groups = [(" ".join(row[:, 1]), " ".join(row[:, 0])) for row in texts]
    for label, aided in (("text_only", False), ("with_source", True)):
        times = []
        for i in range(-1, 21):
            for text, source in groups:
                start = process_time_ns()
                read_text(text, 2027, Cached(), source if aided else None, expected=6)
                if i >= 0:
                    times.append((process_time_ns() - start) / 1e6)
        measurements[label] = {
            "n": len(times), "median_ms": float(np.median(times)),
            "p95_ms": float(np.quantile(times, .95)),
        }
    return {
        "scope": "English paragraph parsing, cached vector lookup, seed expansion, score and p-value.",
        "single_query_cpu": measurements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(timing(args.root), indent=2) + "\n")

