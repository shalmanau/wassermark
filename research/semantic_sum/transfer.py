"""Re-read released S16-G outputs and fixed transformations of the known tail."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

from research.paired_examples.workload import parameters, script
from wassermark import paired_examples as base

from . import reader
from .experiment import COPIES, LEVELS, METHODS, render

ROOT = Path(__file__).resolve().parents[1] / "paired_examples"


def run(root=ROOT):
    data = json.loads((root / "answers.json").read_text())["records"]
    report = json.loads((root / "evaluation.json").read_text())["details"]
    index = {(r["i"], r["model"], r["arm"]): r for r in report}
    if not len(data) == len(index) == len(report) == 120:
        raise ValueError("Incomplete S16-G release")
    summary = defaultdict(Counter)
    paired = defaultdict(Counter)
    timings = defaultdict(list)
    for record in data:
        i, model, arm = (record[k] for k in ("i", "model", "arm"))
        text = record["text"]
        known = index.pop((i, model, arm))
        if known["label"] != record["grade"] or record["digest"] != sha256(text.encode()).hexdigest():
            raise ValueError("Inconsistent text and grade")
        d, seed, value, pair, plain = parameters(i)
        marked = arm in ("joined", "direct")
        key = base.key(seed)
        variants = [("original", text)]
        if arm in ("joined", "joinedplain"):
            ids = pair if marked else plain
            tail = script(d, ids)
            if not text.endswith(tail):
                raise ValueError("Cannot identify the public joined tail")
            head = text.removesuffix(tail)
            variants += [(mode, head + render(d, ids, mode)) for mode in COPIES]

        for style, version in variants:
            for level in LEVELS:
                answers = {}
                for method in METHODS:
                    start = time.process_time_ns()
                    hit = (reader.read(version, key, alpha=level) if method == "Sum" else
                           base.read(version, key, alpha=level, method=method))
                    if style == "original" and level == LEVELS[0]:
                        timings[method].append((time.process_time_ns() - start) / 1e6)
                    good = hit.detected and (hit.bits, hit.value) == (16, value)
                    if marked:
                        result = "correct" if good else "wrong" if hit.detected else "refused"
                    else:
                        result = "false" if hit.detected else "tn"
                    if style == "original" and method != "Sum":
                        if result != known["tests"][f"{method}/{level}"]:
                            raise AssertionError((i, model, arm, method, level, result))
                    names = (f"{style}/{model}/{arm}/{method}/{level}",) if style == "original" else (
                        f"{style}/all/{arm}/{method}/{level}",)
                    for name in names:
                        summary[name]["n"] += 1
                        summary[name][result] += 1
                        if style == "original":
                            summary[name]["quality"] += int(known["quality"])
                            if marked:
                                summary[name]["joint"] += int(good and known["quality"])
                    answers[method] = good
                if marked and style == "original":
                    for method in METHODS[1:]:
                        a, b = int(answers["Sum"]), int(answers[method])
                        paired[f"{model}/{arm}/Sum-{method}/{level}"][f"{a}{b}"] += 1
    if index:
        raise AssertionError("unscored records")
    return {"results": summary, "paired": paired,
            "original_median_cpu_ms": {m:median(values[1:]) for m, values in timings.items()}}


if __name__ == "__main__":
    result = run()
    output = Path(__file__).with_name("transfer.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for title, row in result["results"].items():
        if title.startswith("original") and title.endswith("Sum/0.001"):
            print(title, dict(row))
