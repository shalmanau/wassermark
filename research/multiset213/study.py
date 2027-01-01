"""Fixed paired trials for S213. No prose or choices written to disk."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from random import Random
from statistics import median

from research.confirm211.study import mix, status
from research.holdout198.attacks import local
from research.holdout198.cache import documents, fetch
from research.holdout198.study import EVAL_HASH, digest, messages
from wassermark.meaning_ladder import read16
from wassermark.meaning_native import prepare, safe_bank
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_text import apply
from wassermark.meaning_unordered import send16
from wassermark.word_payload import BinaryBasis

from .codec import PROFILES, S205

SPLITS = {"dev": (0, 80), "s211": (80, 160)}
LENGTHS = (1000, 750, 500)
EVENTS = ("clean", "word", "drop", "group", "undo", "mix")
HISTORY = Path(__file__).parents[1] / "confirm211" / "results" / "articles.jsonl"


def diagnose(profile, state, message):
    """A necessary condition only. The span ignores within-group conflicts."""
    if state is None:
        return dict(rank=0, outside=None, blocked=None)
    origin, buckets = state
    n = profile.width(1)
    mask = (1 << n) - 1
    goal = (profile.project(origin, 1) ^ (int(message, 16) << (n - 16))) & mask
    basis = BinaryBasis()
    blocked = bool(goal & 1)
    for i, op in enumerate(op for row in buckets for op in row):
        v = profile.project(op.step, 1) & mask
        basis.add(v, i)
        if v & 1:
            blocked = False
    outside = bool(basis.reduce(goal)[0])
    assert not blocked or outside
    return dict(rank=basis.rank, outside=outside, blocked=blocked)


def trial(profile, text, bank, message, did, history=None):
    state = profile.geometry(text, bank)
    reader = read16 if profile == S205 else profile.read16
    out = diagnose(profile, state, message)
    out.update(clean="refused", raw_accept=reader(text) is not None)
    if profile == S205:
        packet = send16(text, message, bank)
    else:
        packet = profile.send16(text, message, bank, geometry=state)
    if packet:
        assert not out["outside"] and apply(text, packet.edits) == packet.text
        result = reader(packet.text)
        assert status(result, message) == "ok" and not result.corrected
        assert packet.width in (profile.width(1), profile.width(2))
        depth = 1 if packet.width == profile.width(1) else 2
        out.update(
            clean="ok",
            depth=depth,
            width=packet.width,
            edits=len(packet.edits),
            cost=ReviewCost(text).price(packet.edits),
        )
        damaged = local(packet.text, did)
        edits = list(packet.edits)
        del edits[Random(198781 + int(did)).randrange(len(edits))]
        damaged["undo"] = apply(text, edits)
        damaged["mix"] = mix(packet.text, did)
        for event, changed in damaged.items():
            verdict = status(reader(changed), message)
            out[event] = verdict
            if depth == 2 or event in ("mix", "group"):
                assert verdict == "ok", (profile.name, did, event)
    if history is not None:
        for field in EVENTS + ("edits", "cost", "width"):
            assert history.get(field) == out.get(field), (did, field)
        if packet:
            assert digest(packet.text) == history["sha"]
    return out


def exact_p(gains, losses):
    n = gains + losses
    tail = sum(comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def middle(values):
    values = list(values)
    return round(median(values), 5) if values else None


def summary(rows, profile):
    cells = [r[profile.name] for r in rows]
    sent = [v for v in cells if v["clean"] == "ok"]
    paired_delta = []
    gains = losses = resolved = 0
    for row in rows:
        old, new = row[S205.name], row[profile.name]
        old_ok = old.get("mix") == "ok"
        new_ok = new.get("mix") == "ok"
        gains += new_ok and not old_ok
        losses += old_ok and not new_ok
        resolved += new_ok and bool(old["blocked"])
        if old_ok and new_ok:
            paired_delta.append(new["cost"] - old["cost"])
    return dict(
        n=len(rows),
        outcomes={event: dict(Counter(v[event] for v in cells if event in v))
                  for event in EVENTS},
        level2=sum(v["depth"] == 2 for v in sent),
        cost=middle(v["cost"] for v in sent),
        edits=middle(v["edits"] for v in sent),
        raw_accept=sum(v["raw_accept"] for v in cells),
        full_rank=sum(v["rank"] == profile.width(1) for v in cells),
        outside=sum(v["outside"] is True for v in cells),
        blocked=sum(v["blocked"] is True for v in cells),
        missing_geometry=sum(v["outside"] is None for v in cells),
        vs_S205=dict(
            gains=gains,
            losses=losses,
            resolved_parity=resolved,
            delta=gains - losses,
            exact_p=exact_p(gains, losses),
            both=len(paired_delta),
            median_cost_change=middle(paired_delta),
        ),
    )


def summarize(rows):
    by_length = {}
    for n in LENGTHS:
        group = [r for r in rows if r["n"] == n]
        assert len({r["index"] for r in group}) == len(group) == 80
        by_length[str(n)] = {p.name: summary(group, p) for p in PROFILES}
    return by_length


def run(root, output, split):
    start, stop = SPLITS[split]
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    previous = {}
    if split == "s211":
        for line in HISTORY.read_text().splitlines():
            row = json.loads(line)
            previous[row["index"], row["n"]] = row
    output.mkdir(exist_ok=True, parents=True)
    records = []
    with (output / (split + ".jsonl")).open("w") as log:
        for i, did, n, text in documents(source, start, stop, LENGTHS):
            raw, _ = fetch(root / "cache" / str(n) / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            msg = messages(i, did, [None] * 160)["raw0"][-4:]
            record = dict(index=i, n=n)
            history = None
            if split == "s211":
                ref = previous[i, n]
                assert (ref["id"], ref["sha"], ref["choices"]) == (
                    did, digest(text), len(bank)
                )
                history = ref["trials"]["bag"]
            for profile in PROFILES:
                record[profile.name] = trial(
                    profile, text, bank, msg, did,
                    history if profile == S205 else None,
                )
            records.append(record)
            print(json.dumps(record, separators=(",", ":")), file=log, flush=True)
            if n == LENGTHS[-1]:
                print(split, i, flush=True)
    report = summarize(records)
    (output / (split + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    for n, items in report.items():
        for key, cell in items.items():
            print(n, key, cell["outcomes"]["mix"], cell["vs_S205"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=SPLITS)
    run(**vars(parser.parse_args()))
