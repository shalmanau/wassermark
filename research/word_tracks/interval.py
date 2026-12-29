"""S33c. Upper and lower certificates on fixed outputs after the blind audit."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader
from wassermark.word_track_profile import KINDS, profile
from .profile_cli import get_reader
from .attain_last import additional, attain_last
from .workload import HERE, KEYS


LEVELS = (.01, .001)
MODES = ("rim3", "rim1")


def bracket(reader, text, mode):
    start = process_time()
    q = profile(reader, text)
    elapsed = process_time() - start
    assert q == profile(reader, text, verify=True)
    old = reader.certify(text)
    assert q.clean == reader.detect(text) == old.clean
    assert q.clean <= q.lower <= q.upper <= old.worst
    kinds = {}
    for kind in KINDS:
        lo, hi = q.interval(kind)
        assert hi <= getattr(old, kind)
        if kind == "deletion":
            assert lo == hi == old.deletion
        sites = getattr(q, kind)
        kinds[kind] = dict(lo=lo, hi=hi, old=getattr(old, kind), n=len(sites),
                           exact=sum(s.lower == s.upper for s in sites),
                           rechecked=sum(s.lower > q.clean for s in sites))
    full = dict(clean=q.clean, count=q.count, n=old.units, score=old.score,
                old=old.worst, lo=q.lower, hi=q.upper, kinds=kinds)
    extra = ()
    if any(q.lower <= a < q.upper for a in LEVELS):
        extra = additional()
        q = profile(reader, text, extra=extra, verify=True)
        assert q.upper == full["hi"] and q.lower >= full["lo"]
    full.update(extended=bool(extra), extended_lo=q.lower)
    if mode == "rim1":
        lo, diagnostics = attain_last(reader, text, q, extra)
        assert q.lower <= lo <= q.upper
        full.update(final_lo=lo, last=diagnostics)
    else:
        full["final_lo"] = q.lower
    return full, elapsed


def summarize(rows, alpha):
    result = {}
    for mode in MODES:
        obs = [row[mode] for row in rows]
        stages = {key: sum(r[key] <= alpha for r in obs) for key in
                  ("clean", "old", "hi", "lo", "extended_lo", "final_lo")}
        result[mode] = dict(
            **stages, unknown=stages["final_lo"] - stages["hi"],
            lost=stages["clean"] - stages["final_lo"],
            exact=sum(x["lo"] == x["hi"] for x in obs),
            extended=sum(x["extended"] for x in obs),
            final_exact=sum(x["final_lo"] == x["hi"] for x in obs),
            improved=sum(x["hi"] < x["old"] for x in obs),
            sites_rechecked=sum(u["rechecked"] for x in obs for u in x["kinds"].values()),
            kinds={k: {z: sum(r["kinds"][k][z] <= alpha for r in obs)
                       for z in ("lo", "hi", "old")} for k in KINDS})
    left = result["rim1"]["hi"] - result["rim3"]["final_lo"]
    right = result["rim1"]["final_lo"] - result["rim3"]["hi"]
    result["last_minus_full"] = [left, right]
    result["last_unique_guarantees"] = sum(
        x["rim1"]["hi"] <= alpha < x["rim3"]["final_lo"] for x in rows)
    result["full_unique_guarantees"] = sum(
        x["rim3"]["hi"] <= alpha < x["rim1"]["final_lo"] for x in rows)
    return result


def compare_official(rows, path):
    official = json.loads(path.read_bytes())["records"]
    points = {(r["model"], r["source"]): r for r in official if r["arm"] == "tracks"}
    assert len(points) == len(rows)
    for row in rows:
        rec = points[row["model"], row["source"]]
        assert row["sha"] == rec["sha"]
        for mode in MODES:
            mark = rec["marks"][mode + "-3"]
            assert all(mark[k] == row[mode][k] for k in ("clean", "score", "n"))
            assert mark["worst"] == row[mode]["old"]
            assert all(mark[k] == row[mode]["kinds"][k]["old"] for k in KINDS)


def run(path, rows, out, *, official=None):
    original = sorted((r for r in rows if r["arm"] == "tracks"),
                      key=lambda x: (x["model"], x["source"]))
    assert [(r["model"], r["source"]) for r in original] == [
        (m, i) for m in ("ar", "fast") for i in range(12)]
    tok = vocabulary(path)
    readers = {}
    timings = {k: [] for k in MODES}
    data = []
    t0 = process_time()
    for r in original:
        i = r["source"]
        seed = r["key"]
        assert seed == KEYS[i % 3]
        if seed not in readers:
            primary = get_reader(tok, seed)
            readers[seed] = {"rim3": primary,
                             "rim1": TrackReader(primary.race, mode="rim1", scale=3)}
        record = dict(model=r["model"], source=i, seed=seed, sha=sha256(r["text"].encode()).hexdigest())
        for mode, reader in readers[seed].items():
            record[mode], elapsed = bracket(reader, r["text"], mode)
            timings[mode].append(1000 * elapsed)
        data.append(record)
        print(r["model"], i, *(record[k]["final_lo"] == record[k]["hi"] for k in MODES),
              flush=True)
    if official is not None:
        compare_official(data, official)
    summary = {}
    for model in ("ar", "fast", "all"):
        subset = [r for r in data if model == "all" or r["model"] == model]
        summary[model] = {str(a): summarize(subset, a) for a in LEVELS}
        for a in LEVELS:
            p = summary[model][str(a)]
            print(model, a, *(f'{k}={p[k]["hi"]}..{p[k]["final_lo"]}' for k in MODES),
                  "last_minus_full", p["last_minus_full"])
    print("seconds CPU including extra probes and reader construction", process_time() - t0)
    for k in MODES:
        print(k, "base profile ms CPU median, p95", median(timings[k]), np.percentile(timings[k], 95))
    out.write_text(json.dumps(dict(summary=summary, rows=data), indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--raw", type=Path, help="Local post-audit rerun from the GPU export directory")
    parser.add_argument("--output", type=Path, default=HERE / "interval.json")
    args = parser.parse_args()
    if args.raw:
        rows = [json.loads(line) for m in ("ar", "fast")
                for line in (args.raw / (m + ".jsonl")).read_bytes().splitlines()]
        reference = None
    else:
        rows = json.loads((HERE / "answers.json").read_bytes())
        reference = HERE / "results.json"
    run(args.tokenizer, rows, args.output, official=reference)


if __name__ == "__main__":
    main()
