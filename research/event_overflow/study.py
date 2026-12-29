"""S37 frozen replay and fresh controls. No model downloads or generation."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from research.edited_orders.score import verdict
from research.edited_orders.tasks import cases, ARMS, HERE as ARCHIVE
from wassermark import event_code as ec, event_extra as lex
from wassermark.event_reader import EventCosts
from wassermark.exercise_reader import CompleteExerciseReader as Old, ExerciseKey
from wassermark.prose_generate import vocabulary
from .reader import SHAPE, Q, OverflowReader, read, extra_price, _total


HERE = Path(__file__).parent
KEYS = (636911, 636919, 636929)
LEVELS = (.001, .01)
LABELS = ("S26b", "S37", "R10c", "R10c+S37")
NEED = (75, 85, 100)
ARCHIVE_SHA256 = "07037ba601d19cd9c36df66b6ea6470f607f868bb361ca7e05cbf3ace4dfdd2e"


def summarize(samples):
    return dict(n=len(samples), median_us=float(np.median(samples)),
                p95_us=float(np.percentile(samples, 95)), mean_us=float(np.mean(samples)))


def save(name, report):
    (HERE/f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def replay(tokenizer):
    buf = (ARCHIVE/"outputs.jsonl").read_bytes()
    assert hashlib.sha256(buf).hexdigest() == ARCHIVE_SHA256
    outputs = {r["id"]: r["text"] for r in map(json.loads, buf.splitlines())}
    refs = {r["id"]: r for r in json.loads((ARCHIVE/"results.json").read_bytes())["records"]}
    assert sorted(outputs) == sorted(refs) == list(range(450))
    counts = {arm: {str(t): {name: Counter() for name in LABELS} for t in LEVELS}
              for arm in ARMS}
    joint_times, rows_times, overhead, subset_times = [], [], [], []
    changes, flagged, changed_ids = [], [], set()
    affected = Counter()
    for c in cases():
        reader = OverflowReader(tokenizer, ExerciseKey.demo(c["seed"]))
        for j, arm in enumerate(ARMS):
            idx = c["i"]*5+j
            doc, ref = outputs[idx], refs[idx]
            rows = lex.extract(doc)
            t0 = time.process_time_ns()
            old = Old.evaluate(reader, doc)
            t1 = time.process_time_ns()
            new = reader._after(doc, old)
            t2 = time.process_time_ns()
            joint_times.append((t1-t0)/1000)
            overhead.append((t2-t1)/1000)
            t0 = time.process_time_ns()
            hit = read(reader.events, rows)
            rows_times.append((time.process_time_ns()-t0)/1000)
            assert reader.evaluate(doc) == new and tuple(ref["shape"]) == ec.shape(rows)
            if ec.shape(rows) == SHAPE:
                subset_times.append(overhead[-1])
                affected[(type(old.costs).__name__)] += 1
            changed = False
            for level in LEVELS:
                before = reader.events.read(rows, alpha=level)
                after = read(reader.events, rows, alpha=level)
                was, now = old.decide(level), new.decide(level)
                states = [verdict(h, c) for h in (before, after, was, now)]
                assert states[0] == ref["state"] and states[2] == ref["joint"][str(level)][1]
                for label, state in zip(LABELS, states, strict=True):
                    counts[arm][str(level)][label][state] += 1
                if before != after or was != now:
                    changed = True
                    changes.append(dict(id=idx, alpha=level, arm=arm, states=states,
                                        fee_event=after.p, fee_combined=now.p, bits=after.bits))
                if (before.detected and before != after) or (was.detected and was != now):
                    flagged.append([idx, level, "changed previous output"])
                if idx in NEED:
                    if states != ["miss", "correct", "miss", "correct"]:
                        flagged.append([idx, level, states])
                elif before != after or was != now:
                    flagged.append([idx, level, states])
            if changed:
                changed_ids.add(idx)
            assert hit == read(reader.events, rows, alpha=.001)
    ok = not flagged and changed_ids == set(NEED) and len(changes) == len(NEED)*2
    results = dict(sha256=ARCHIVE_SHA256, docs=len(outputs), counts=counts, changes=changes,
                   profiles=affected, timings=dict(r10c=summarize(joint_times),
                       r10c_extra=summarize(overhead), r10c_extra_on_profile=summarize(subset_times),
                       s37_no_lex=summarize(rows_times)), exceptions=flagged, passed=ok)
    save("replay", results)
    print("S35", changes, "passed", ok, flush=True)
    return ok


def _positive(code, seed, n):
    rng = np.random.default_rng([636931, seed, n])
    for i in range(500):
        slot = i if i < 2 else 257 if i == 2 else int(rng.integers(ec.rs.SIZES[n]))
        data = ec.extract_bytes(slot)
        rows = list(code.encode(data, n=n))
        if n < 4:
            rows.extend(map(tuple, rng.integers(Q, size=(4-n, 3)).tolist()))
        order = rng.permutation(len(rows))[:4]
        yield data, tuple(rows[k] for k in order)


def _negative():
    rng = np.random.default_rng(636949)
    for i in range(6000):
        rows = tuple(zip(*(rng.choice(Q, 4, replace=False).tolist() for _ in range(3)), strict=True))
        yield rows


def _run_control(reader, rows, lang):
    text = lex.render(rows, lang)
    observed = lex.extract(text)
    assert rows == observed and ec.shape(rows) == SHAPE
    old = reader.events.read(rows)
    new = read(reader.events, rows)
    # Both standalone fees are below .001; higher threshold cannot add candidates.
    assert _total(ec.full_plan(*SHAPE)[2], rows) < .001
    base = Old.evaluate(reader, text)
    combined = reader._after(text, base)
    by_level = {level: (old, new, base.decide(level), combined.decide(level))
                for level in LEVELS}
    return type(base.costs).__name__, by_level


def positives(reader, seed):
    cases_by_n = {}
    exceptions = []
    for n in range(2, 7):
        states = {name: Counter() for name in LABELS}
        routes = Counter()
        changed, conflicts = 0, 0
        for i, (data, rows) in enumerate(_positive(reader.events, seed, n)):
            route, outcomes = _run_control(reader, rows, ("en", "ru")[i % 2])
            routes[route] += 1
            for k, h in zip(LABELS, outcomes[.001], strict=True):
                states[k][verdict(h, dict(marked=True, data=data))] += 1
            changed += outcomes[.001][2] != outcomes[.001][3]
            conflicts += outcomes[.001][1].reason == "conflict"
            for level, (old, new, base, joint) in outcomes.items():
                if n == 2:
                    data_ok = new.data == data if new.detected else (
                        new.reason == "conflict" and len(set(reader.events._exact(rows, 2))) == 2)
                    ok = (data_ok and not old.detected and
                          (not base.detected or joint == base) and
                          (not joint.detected or verdict(joint, dict(marked=True, data=data)) == "correct"))
                else:
                    ok = (old == new and old.detected and old.data == data and
                          base == joint and not tuple(reader.events._exact(rows, 2)))
                if not ok:
                    exceptions.append([seed, n, i, level])
        cases_by_n[str(n)] = dict(states=states, routes=routes, changes=changed, refusals=conflicts)
    return dict(profile=cases_by_n, exceptions=exceptions)


def negatives(reader, seed):
    hits = {str(level): Counter({name: 0 for name in LABELS}) for level in LEVELS}
    routes = Counter()
    old_changes = 0
    extras = []
    for i, rows in enumerate(_negative()):
        lang = ("en", "ru")[i % 2]
        route, outcomes = _run_control(reader, rows, lang)
        routes[route] += 1
        for level, result in outcomes.items():
            for name, h in zip(LABELS, result, strict=True):
                hits[str(level)][name] += h.detected
            for old, new in (result[:2], result[2:]):
                old_changes += old.detected and old != new
            if (not result[0].detected and result[1].detected or
                    not result[2].detected and result[3].detected):
                extras.append([seed, i, level])
    tests = []
    for level in LEVELS:
        for detector in LABELS[1::2]:
            k = hits[str(level)][detector]
            p = binomtest(k, 6000, level, alternative="greater").pvalue
            tests.append(dict(detector=detector, level=level, count=k, p_greater=p,
                              bonferroni=min(1., p*12)))
    return dict(n=6000, hits=hits, tests=tests, routes=routes, changed_previous=old_changes,
                new_alarms=extras)


def controls(tokenizer):
    out = {}
    ok = True
    tic = time.process_time()
    for seed in KEYS:
        reader = OverflowReader(tokenizer, ExerciseKey.demo(seed))
        pos = positives(reader, seed)
        neg = negatives(reader, seed)
        ok &= not pos["exceptions"] and not neg["changed_previous"]
        ok &= all(t["bonferroni"] > .05 for t in neg["tests"])
        out[seed] = dict(positives=pos, negatives=neg)
        print("Control", seed, "hits", neg["hits"], "positive exceptions", len(pos["exceptions"]),
              "cpu", round(time.process_time()-tic, 2), flush=True)
    save("control", dict(seeds=out, passed=ok, cpu_s=time.process_time()-tic))
    return ok


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--stage", choices=("replay", "control", "all"), default="all")
    args = parser.parse_args()
    tok = vocabulary(args.tokenizer)
    ok = True
    if args.stage in ("replay", "all"):
        ok &= replay(tok)
    if args.stage in ("control", "all"):
        ok &= controls(tok)
    if not ok:
        raise SystemExit("A S37 gate failed. Inspect the saved report.")
