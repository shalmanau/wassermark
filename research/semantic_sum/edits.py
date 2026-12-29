"""Supplementary S16-E decoding, using the fixed 4B experiment and all widths."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

from research.rewriter4.tasks import PROMPTS, cases
from wassermark import paired_examples as base

from . import reader
from .experiment import LEVELS, METHODS


def run(rows):
    by_id = {r["id"]: r["text"] for r in rows}
    jobs = cases()
    if len(by_id) != len(rows) or set(by_id) != set(range(len(jobs) * len(PROMPTS))):
        raise ValueError("Missing or repeated S16-E jobs")
    identity = sha256(json.dumps(sorted(by_id.items()),ensure_ascii=False).encode()).hexdigest()
    stats = defaultdict(Counter)
    paired = defaultdict(Counter)
    overlap = defaultdict(Counter)
    reasons = defaultdict(Counter)
    times = defaultdict(list)

    for i, job in enumerate(jobs):
        d, w, value = job["domain"], job["bits"], job["value"]
        expected = reader.observations(base.DOMAINS[d], base.rank(*job["pair"]))
        keys = base.key(job["seed"])
        for j, style in enumerate([*PROMPTS, "clean"]):
            text = job["text"] if style == "clean" else by_id[i * len(PROMPTS) + j]
            shape = reader.group(base.DOMAINS[d], base.facts_from(text))
            matched = sum(sum((Counter(vals) & obs).values()) for vals, obs in zip(expected, shape))
            overlap[f"{style}/{w}"][matched] += 1
            answers = {}
            for method in METHODS:
                start = time.process_time_ns()
                hit = (reader.read(text, keys, alpha=.01) if method == "Sum" else
                       base.read(text, keys, alpha=.01, method=method))
                times[method].append((time.process_time_ns() - start) / 1e6)
                for level in LEVELS:
                    pos = hit.detected and hit.p <= level
                    good = pos and (hit.bits, hit.value) == (w, value)
                    if w is None:
                        result = "false" if pos else "tn"
                    else:
                        result = "correct" if good else "wrong" if pos else "refused"
                    for part in ("all", base.DOMAINS[d].name):
                        stats[f"{style}/{w}/{method}/{level}/{part}"][result] += 1
                    if method == "Sum" and w is not None and not good:
                        reasons[f"{style}/{w}/{level}"][
                            "lost" if matched < 5 else "risk" if hit.p > level else "tie_or_other"
                        ] += 1
                    answers[method, level] = good
            if w is not None:
                for method in METHODS[1:]:
                    for level in LEVELS:
                        a, b = int(answers["Sum",level]), int(answers[method,level])
                        paired[f"{style}/{w}/Sum-{method}/{level}"][f"{a}{b}"] += 1
    return {"text_sha256": identity, "results": stats, "paired": paired,
            "overlap": overlap, "miss_diagnosis": reasons,
            "median_cpu_ms": {m:median(values[1:]) for m, values in times.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    opt = parser.parse_args()
    raw = opt.outputs.read_text()
    rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(t) for t in raw.splitlines()]
    result = run(rows)
    output = Path(__file__).with_name("edits.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for mode in PROMPTS:
        for width in (0,8,16,None):
            print(mode, width, [dict(result["results"][f"{mode}/{width}/{m}/0.001/all"]) for m in METHODS])
    print("Transfer",dict(result["miss_diagnosis"]))
