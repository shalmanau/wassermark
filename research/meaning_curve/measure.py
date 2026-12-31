"""Measure record delivery on paired prefixes; no language scores are inferred."""

from __future__ import annotations

import argparse
import json
import random
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

from research.meaning_native.experiment import Receiver, trials
from research.meaning_native.outcomes import compare, fraction
from research.meaning_native.panels import emit, lines
from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import Editor
from wassermark.meaning_literal import local_required
from wassermark.meaning_native import prepare, propose, write
from wassermark.meaning_text import words

from .sample import TARGETS


def payloads(did):
    return {
        "raw32": dict(trials(did))["raw0"],
        "ascii": "test",
        "ru": "да",
        "three": "sos",
        "raw64": random.Random(180000 + int(did)).randbytes(8).hex(),
    }


def measure(runtime, source, dest, *, start=0, stop=24):
    dest.mkdir(exist_ok=True, parents=True)
    data = lines(source)
    receiver = Receiver()
    editor = Editor(runtime, threads=1)
    try:
        for i, row in enumerate(data):
            if not start <= i < stop:
                continue
            did = row["id"]
            for target in TARGETS:
                n, end = row["cuts"][str(target)]
                text = row["text"][:end]
                assert len(words(text)) == n and (
                    n == 1000 if target == 1000 else abs(n - target) <= 32
                )
                t0 = time.perf_counter()
                groups = propose(editor, text)
                bank = prepare(text, [o for group in groups.values() for o in group])
                cpu = time.perf_counter() - t0
                scores = {}
                for name, msg in payloads(did).items():
                    tick = time.perf_counter()
                    pack = write(text, msg, bank)
                    elapsed = time.perf_counter() - tick
                    rec = dict(required=local_required(msg), ok=False, seconds=elapsed)
                    if pack:
                        answer = receiver.verify(pack.text, msg)
                        rec.update(
                            ok=answer["copy"]["exact"],
                            retyped=answer["retyped"]["exact"],
                            wrong=answer["copy"]["wrong"],
                            profile=answer["copy"].get("method"),
                            edits=len(pack.edits),
                            digest=sha256(pack.text.encode()).hexdigest(),
                        )
                    scores[name] = rec
                out = dict(
                    index=i,
                    id=did,
                    target=target,
                    words=n,
                    analysis=cpu,
                    capacity=bound(text, bank),
                    parts=len(bank),
                    scores=scores,
                )
                (dest / f"{did}_{target}.json").write_text(json.dumps(out) + "\n")
                flags = "".join("+" if v["ok"] else "-" for v in scores.values())
                print(
                    i,
                    n,
                    round(out["capacity"], 1),
                    flags,
                    round(time.perf_counter() - t0, 2),
                    flush=True,
                )
    finally:
        receiver.close()


def summarize(source, dest, output):
    data = lines(source)
    summary = {}
    groups = {}
    all_rows = []
    for target in TARGETS:
        rows = [json.loads((dest / f"{d['id']}_{target}.json").read_text()) for d in data]
        assert all(r["target"] == target for r in rows)
        all_rows += rows
        totals = {}
        for key in payloads(rows[0]["id"]):
            flags = {r["id"]: r["scores"][key]["ok"] for r in rows}
            totals[key] = fraction(sum(flags.values()), len(rows))
            if key == "raw32":
                groups[target] = flags
        summary[target] = dict(
            delivery=totals,
            median_words=median(r["words"] for r in rows),
            median_capacity=median(r["capacity"] for r in rows),
            median_seconds=median(r["analysis"] + r["scores"]["raw32"]["seconds"] for r in rows),
        )
        print(target, {k: v["k"] for k, v in totals.items()})
    paired = compare(groups[1500], groups[1000])
    errors = sum(rec.get("wrong", False) for r in all_rows for rec in r["scores"].values())
    retape = sum(
        bool(rec["ok"] and not rec.get("retyped")) for r in all_rows for rec in r["scores"].values()
    )
    output.mkdir(exist_ok=True, parents=True)
    emit(
        output / "summary.json",
        dict(groups=summary, paired_1500_1000=paired, wrong=errors, lost_on_retyping=retape),
    )
    (output / "prefixes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows))
    print("paired", paired, "wrong", errors, "retyped losses", retape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("runtime", "source", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=24)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        summarize(a.source, a.dest, a.report)
    else:
        measure(a.runtime, a.source, a.dest, start=a.start, stop=a.stop)
