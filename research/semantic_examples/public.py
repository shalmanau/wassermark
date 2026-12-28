"""Small public S13 subset and a CPU-only verifier. Only allow-listed generated fields."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .assessment import MODES, compare, summarize
from .blind import MODELS, collect, dump, inputs
from .gpu_data import make
from .reader import Matcher
from .transform import verify

HERE = Path(__file__).parent
FLAGS = ("answers", "calculation", "natural", "complete", "repetitive")
FORBIDDEN = re.compile(r"https?://|/workspace/|@|bearer |api[_-]?key|session[_-]?id|password", re.I)


def export(run: Path, folder: Path, internal: Path, out: Path) -> None:
    ar = run / "ar.jsonl"
    fast = run / "fast.jsonl"
    runtime = json.loads((run / "run.json").read_text())
    benchmark = json.loads(internal.read_text())
    sources, _ = inputs((ar, fast))
    texts = verify(ar, fast, folder)
    results = collect(folder)
    models = {}
    for model in MODELS:
        obj = runtime["models"][model]
        data = {field:obj[field] for field in ("name", "revision", "parameters")}
        data["gpu"] = [{k:dev[k] for k in ("name", "peak")} for dev in obj["devices"]]
        models[model] = data
    settings = {k:runtime[k] for k in ("temp", "top", "threshold", "subblock", "limit", "dtype")}
    rows = []
    for key in sorted(texts):
        model, source, arm = key.split("/")
        scores = {k:results[key]["grade"][k] for k in FLAGS}
        release = {k:sources[key][k] for k in ("tokens","capped","seconds","prompt_tokens")}
        versions = dict(**texts[key], Independent=results[key]["ru"])
        if set(versions) != set(MODES) or any(FORBIDDEN.search(s) for s in versions.values()):
            raise ValueError(f"unapproved text field {key}")
        rows.append(dict(model=model, source=source, arm=arm, scores=scores, copies=versions, **release))
    # No prompts, keys, seeds, token streams, trace logs, session identifiers or freeform notes.
    package = dict(models=models, settings=settings, rows=rows)
    out.mkdir(exist_ok=True, parents=True)
    identity = dump(out / "pairs.json", package)
    measurements = []
    for row in benchmark["rows"]:
        measurements.append({k:row[k] for k in (
            "model", "arm", "source", "quality", "repetitive", "manual", "recognition")})
    report = dict(sha256=identity, gate=benchmark["gate"], summary=benchmark["summary"],
                  editor=benchmark["inputs"]["editor"]["models"], rows=measurements)
    dump(out / "assessment.json", report)
    print("exported sha256", identity)


def remove_timing(report):
    result = json.loads(json.dumps(report))
    for group in result.values():
        for item in group["modes"].values():
            item.pop("median_us")
    return result


def check(directory: Path = HERE):
    from .blind import digest
    report = json.loads((directory / "assessment.json").read_text())
    if report["sha256"] != digest(directory / "pairs.json"):
        raise ValueError("published examples changed")
    raw = json.loads((directory / "pairs.json").read_text())
    manual = json.loads((HERE / "pilot_roles.json").read_text())
    matcher = Matcher()
    _, truth = make()
    rows = []
    for item in raw["rows"]:
        key = "/".join(item[k] for k in ("model", "source", "arm"))
        answer = next(r for r in truth if r["source"] == item["source"] and r["arm"] == item["arm"])
        recognition = compare(matcher, item["copies"], answer)
        rows.append(dict(model=item["model"], arm=item["arm"], source=item["source"],
                         quality=all(item["scores"][f] for f in FLAGS[:-1]),
                         repetitive=item["scores"]["repetitive"], manual=manual[key],
                         recognition=recognition))
    if len(rows) != 24:
        raise ValueError("incomplete sample")
    # Match the order of the normal paired assessment, not alphabetical sort.
    rows.sort(key=lambda r:(MODELS.index(r["model"]), r["source"], r["arm"] != "plain"))
    for measured, pinned in zip(rows,report["rows"],strict=True):
        for mode in MODES:
            measured["recognition"][mode]["cpu_ns"] = pinned["recognition"][mode]["cpu_ns"]
        if measured != pinned:
            raise ValueError("reader output changed")
    if remove_timing(summarize(rows)) != remove_timing(report["summary"]):
        raise ValueError("summary changed")
    print("verified", len(rows), "paired texts", len(MODES), "views")
    for model in MODELS:
        for arm in ("plain", "marked"):
            group = [r for r in raw["rows"] if r["model"] == model and r["arm"] == arm]
            print(model,arm,"average BPE",round(statistics.mean(r["tokens"] for r in group),2),
                  "average s",round(statistics.mean(r["seconds"] for r in group),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--internal", type=Path)
    opts = parser.parse_args()
    if opts.run is not None:
        if opts.folder is None or opts.internal is None:
            parser.error("export requires --folder and --internal")
        export(**vars(opts))
    check(opts.out)
