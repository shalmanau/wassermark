"""Measure capacity and actual payload recovery with one message per document."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random
from statistics import median, mean
import subprocess
import sys
import time

from research.dense194.baselines import dataset
from wassermark.meaning_boundary import bound
from wassermark.meaning_native import safe_bank, write
from wassermark.meaning_syntax import _load
from wassermark.meaning_text import Edit, WORD_RE, apply

from .generator import Models, additions


def process_texts(strings):
    """Run only the copy reader. No original, expected value or editor in the pipe."""
    reader = """
import json
import sys
from research.meaning_native.blind import result
for line in sys.stdin:
    value = json.loads(line)
    assert isinstance(value, str)
    print(json.dumps(result(value)))
"""
    proc = subprocess.run(
        [sys.executable, "-c", reader], text=True, capture_output=True, check=True,
        input="".join(json.dumps(s, ensure_ascii=False) + "\n" for s in strings),
    )
    out = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(out) == len(strings)
    return out


def describe(values):
    return dict(
        minimum=min(values), maximum=max(values), median=median(values),
        mean=mean(values), zeros=sum(v == 0 for v in values),
    )


def bootstrap(values):
    rng = random.Random(20732)
    samples = [rng.choices(values, k=len(values)) for _ in range(5000)]
    avg = sorted(map(mean, samples))
    med = sorted(map(median, samples))
    return dict(mean=[avg[124], avg[4874]], median=[med[124], med[4874]])


def summarize(rows, load_cpu):
    growth = [row["capacity"][1] - row["capacity"][0] for row in rows]
    shifts = [int(row["new"]["status"] == "ok") - int(row["old"]["status"] == "ok")
              for row in rows]
    counts = Counter(shifts)
    n = counts[1] + counts[-1]
    smaller = min(counts[1], counts[-1])
    two_sided = min(1.0, 2 * sum(comb(n, k) for k in range(smaller + 1)) / 2**n)
    return dict(
        articles=len(rows), additional=sum(row["added"] for row in rows),
        positions=sum(row["positions"] for row in rows),
        used=sum(len(row["used"]) for row in rows),
        using_articles=sum(bool(row["used"]) for row in rows),
        kinds=dict(sum((Counter(row["kinds"]) for row in rows), Counter())),
        capacity_before=describe([row["capacity"][0] for row in rows]),
        capacity_after=describe([row["capacity"][1] for row in rows]),
        growth=describe(growth), growth_ci=bootstrap(growth),
        at_least_five=sum(v >= 5 - 1e-10 for v in growth),
        old=Counter(row["old"]["status"] for row in rows),
        new=Counter(row["new"]["status"] for row in rows),
        improved=counts[1], lost=counts[-1], fraction=mean(shifts),
        fraction_ci=bootstrap(shifts)["mean"], paired_p=two_sided,
        startup_cpu=load_cpu, addition_cpu=describe([row["cpu"] for row in rows]),
    )


def compare(folder, work, split):
    start = time.process_time()
    models = Models.load(work)
    _load("ru", (folder / "parser").resolve())
    load_cpu = time.process_time() - start
    path = work / (split + ".jsonl")
    directory = work / ("base" if split == "dev" else split + "-base")
    raw = []
    rows = []
    submissions = []
    for index, (doc, text) in enumerate(dataset(path)):
        assert len(WORD_RE.findall(text)) == 1000
        base = json.loads((directory / (doc + ".json")).read_text())
        assert base["sha"] == sha256(text.encode()).hexdigest()
        bank = [Edit(**v) for v in base["bank"]]
        assert bound(text, bank) == base["capacity"]
        start = time.process_time()
        extra = additions(text, bank, folder, models)
        cpu = time.process_time() - start
        full = bank + extra
        assert list(safe_bank(text, full)) == full
        capacity = [base["capacity"], bound(text, full)]
        assert capacity[1] >= capacity[0] - 1e-10
        msg = random.Random(154000 + int(doc)).randbytes(4).hex()
        row = dict(
            article=index, added=len(extra), positions=len({e.start for e in extra}),
            kinds=Counter(e.kind for e in extra), capacity=capacity, cpu=cpu, used=[],
        )
        private = dict(text=text, extra=[asdict(e) for e in extra])
        for method, options in (("old", bank), ("new", full)):
            start = time.process_time()
            packet = write(text, msg, options)
            info = dict(cpu=time.process_time() - start, status="refused")
            row[method] = info
            if packet is None:
                continue
            assert apply(text, packet.edits) == packet.text
            submissions.append((info, msg, packet.text))
            info["edits"] = len(packet.edits)
            info["width"] = packet.width
            if method == "new":
                row["used"] = [i for i, e in enumerate(extra) if e in packet.edits]
                assert len(row["used"]) == sum(e.kind.startswith("growth-") for e in packet.edits)
                private["marked"] = packet.text
                private["selected"] = [asdict(e) for e in packet.edits]
        rows.append(row)
        raw.append(private)
        print(index, len(extra), round(capacity[1] - capacity[0], 3),
              "cpu", round(cpu, 3), flush=True)
    results = process_texts([s for _, _, s in submissions])
    for (info, msg, _), result in zip(submissions, results, strict=True):
        status = result["status"]
        if status == "ok" and result["value"] != msg:
            status = "wrong"
        info["status"] = status
        info["method"] = result.get("method")
    details = dict(source_sha256=sha256(path.read_bytes()).hexdigest(),
                   total=summarize(rows, load_cpu), rows=rows)
    (work / (split + "-private.json")).write_text(json.dumps(raw, ensure_ascii=False))
    (work / (split + "-results.json")).write_text(json.dumps(details, indent=2) + "\n")
    print(details["total"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("split", choices=("dev", "control"))
    compare(**vars(cli.parse_args()))
