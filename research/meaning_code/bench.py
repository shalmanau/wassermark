"""Reproduce the binary-channel experiment from PLAN.md, using one CPU thread."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import mean, median
import time

from wassermark.meaning_code import MeaningCode, serialized_width

PROFILES = {"exact": (False, False), "sub": (False, True), "sync": (True, True)}
LEVELS = (.001, .01)
SEEDS = (87011, 87029, 87043)
SLOTS = (18, 24, 30, 36, 44, 52)
N = 192
OUT = Path(__file__).parent


def instance(key, mode, alpha):
    sync, correct = PROFILES[mode]
    return MeaningCode(key, alpha=alpha, sync=sync, correct=correct)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = p + z ** 2 / (2 * n)
    delta = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n)
    return [max(0., center - delta) / (1 + z ** 2 / n),
            min(1., (center + delta) / (1 + z ** 2 / n))]


def negatives():
    count, size = 30_000, 96
    key = Random(87070).randbytes(32)
    fixed = (0, 0, 1) * (size // 3)
    records = []
    for mode in PROFILES:
        for alpha in LEVELS:
            code = instance(key, mode, alpha)
            for law in ("fixed_key_fair_bits", "fixed_bits_random_key"):
                counts = Counter()
                for seed in SEEDS:
                    r = Random(seed + 8100)
                    for _ in range(count // len(SEEDS)):
                        if law == "fixed_key_fair_bits":
                            row = tuple(b & 1 for b in r.randbytes(size))
                            hit = code.decode(row)
                        else:
                            hit = instance(r.randbytes(32), mode, alpha).decode(fixed)
                        counts[hit.reason] += 1
                hits = sum(counts[reason] for reason in
                           ("clean", "substitution", "insertion", "deletion"))
                bound = code.false_alarm(size)
                assert bound <= alpha
                record = dict(mode=mode, alpha=alpha, law=law, length=size, n=count,
                              hits=hits, rate=hits / count, p=bound,
                              interval=wilson(hits, count), reasons=dict(counts))
                records.append(record)
                print(mode, alpha, law, hits, count, flush=True)
    return records


def inputs():
    for seed in SEEDS:
        r = Random(seed)
        for rep in range(10):
            key = r.randbytes(32)
            bits = tuple(b & 1 for b in r.randbytes(N))
            order = r.sample(range(N), N)
            prices = tuple(r.choice((.25, .5, 1., 1.5, 2., 4.)) for _ in range(N))
            messages = {}
            for name, length, width in (("digit", 1, 5), ("byte", 1, 10), ("pair", 2, 18)):
                while True:
                    data = r.randbytes(length)
                    if serialized_width(data) == width:
                        messages[name] = data
                        break
            yield seed, rep, key, bits, order, prices, messages


def payloads():
    results, paired = {}, {}
    for seed, rep, key, bits, order, prices, messages in inputs():
        for mode in PROFILES:
            for alpha in LEVELS:
                reader = instance(key, mode, alpha)
                for slots in SLOTS:
                    active = set(order[:slots])
                    costs = [v if i in active else None for i, v in enumerate(prices)]
                    flat = [1. if i in active else None for i in range(N)]
                    for name, data in messages.items():
                        d = reader.required(N, data)
                        rank = reader.rank(costs, data)
                        marked = reader.encode(bits, costs, data)
                        rec = results.setdefault((mode, alpha, slots, name, d), [])
                        row = dict(seed=seed, rep=rep, rank=rank, sent=marked is not None)
                        rec.append(row)
                        if not marked:
                            if not reader.sync:
                                assert rank < d
                            continue
                        x = marked.bits
                        assert reader.certify(x) and reader.decode(x).data == data
                        assert set(marked.changed) <= active
                        assert rank == marked.rank and marked.required == d
                        pos = order[0]
                        if reader.correct:
                            sub = x[:pos] + (x[pos] ^ 1,) + x[pos + 1:]
                            assert reader.decode(sub).data == data
                        if reader.sync:
                            assert reader.decode(x[:pos] + x[pos + 1:]).data == data
                            assert reader.decode(x[:pos] + (rep % 2,) + x[pos:]).data == data
                        row.update(cost=marked.cost, changes=len(marked.changed),
                                   attempts=marked.attempts)
                        if not reader.sync:
                            first = reader.encode(bits, flat, data, optimize=False)
                            pivot = reader.encode(bits, costs, data, optimize=False)
                            assert first and pivot and pivot.cost >= marked.cost
                            plain = sum(prices[j] for j in first.changed)
                            row.update(plain=plain, pivot=pivot.cost)
                            if slots == 44 and name == "pair" and alpha == .001:
                                paired.setdefault(mode, []).append((plain, pivot.cost, marked.cost))
    summary = []
    for (mode, alpha, slots, name, d), rows in results.items():
        valid = [q for q in rows if q["sent"]]
        total, good = len(rows), len(valid)
        out = dict(mode=mode, alpha=alpha, slots=slots, message=name, required=d,
                   total=total, sent=good, interval=wilson(good, total),
                   by_seed=[sum(t["sent"] for t in rows if t["seed"] == seed)
                            for seed in SEEDS],
                   rank_histogram=dict(sorted(Counter(t["rank"] for t in rows).items())),
                   full=sum(t["rank"] == d for t in rows),
                   partial_sent=sum(t["rank"] < d for t in valid))
        if valid:
            for label in ("changes", "cost", "attempts", "plain", "pivot"):
                if label in valid[0]:
                    out[label] = mean(t[label] for t in valid)
            out["max_attempts"] = max(t["attempts"] for t in valid)
        summary.append(out)
    comparisons = {}
    for mode, triples in paired.items():
        ds = [[a - c for a, b, c in triples], [b - c for a, b, c in triples]]
        comparisons[mode] = {}
        for label, delta in zip(("plain", "pivot"), ds, strict=True):
            r = Random(87064)
            means = sorted(mean(r.choices(delta, k=len(delta))) for _ in range(5000))
            comparisons[mode][label] = dict(n=len(delta), mean=mean(delta),
                                             interval=[means[125], means[4874]])
    return dict(cases=summary, paired_reductions=comparisons)


def edits(x):
    for i, old in enumerate(x):
        yield "substitution", x[:i] + (old ^ 1,) + x[i + 1:]
        yield "deletion", x[:i] + x[i + 1:]
    for i in range(len(x) + 1):
        for bit in (0, 1):
            yield "insertion", x[:i] + (bit,) + x[i:]


def boundaries():
    rec = []
    for seed in SEEDS:
        r = Random(seed + 8200)
        for n in (31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512):
            data = b"8" if n < 60 else b"\x00\xff"
            x = tuple(b & 1 for b in r.randbytes(n))
            reader = MeaningCode(r.randbytes(32))
            marked = reader.encode(x, [1.] * n, data)
            checked = Counter()
            if marked:
                for kind, y in edits(marked.bits):
                    hit = reader.decode(y)
                    assert hit.data == data and hit.reason == kind
                    checked[kind] += 1
            rec.append(dict(seed=seed, n=n, bytes=len(data), sent=bool(marked),
                            checked=dict(checked)))
    return rec


def timing():
    def measure(f, runs):
        for _ in range(5):
            f()
        times = []
        for _ in range(runs):
            start = time.perf_counter_ns()
            f()
            times.append((time.perf_counter_ns() - start) / 1e6)
        return dict(n=runs, median_ms=median(times), p95_ms=sorted(times)[int(.95*runs)-1])

    _, _, key, bits, order, prices, messages = next(inputs())
    costs = [v if i in order[:44] else None for i, v in enumerate(prices)]
    records = []
    for mode in PROFILES:
        reader = instance(key, mode, .001)
        data = messages["pair"]
        marked = reader.encode(bits, costs, data)
        assert marked
        records.append(dict(mode=mode, read=measure(lambda: reader.decode(marked.bits), 1000),
                            fresh=measure(lambda: instance(key, mode, .001).decode(marked.bits), 300),
                            write=measure(lambda: reader.encode(bits, costs, data), 100)))
    return dict(version=platform.python_version(), machine=platform.machine(),
                n=N, slots=44, bytes=2, records=records)


def long_frames():
    r = Random(87065)
    records = []
    for name, text in (("empty", ""), ("digit", "7"), ("byte", "A"), ("ru", "Я"),
                       ("english", "Test"), ("russian", "Тест"), ("mixed", "Май 2026"),
                       ("utf8", "Код 🙂 42\x00"), ("binary", r.randbytes(128))):
        data = text.encode() if isinstance(text, str) else text
        d = serialized_width(data)
        n = max(192, d + 72)
        bits = tuple(b & 1 for b in r.randbytes(n))
        code = MeaningCode(r.randbytes(32))
        result = code.encode(bits, [1.] * n, data)
        assert result and code.decode(result.bits).data == data
        assert code.decode(result.bits[:n // 2] + result.bits[n // 2 + 1:]).data == data
        records.append(dict(name=name, bytes=len(data), frame=d, raw=serialized_width(len(data)),
                            n=n, required=result.required, changes=len(result.changed)))
    return records


if __name__ == "__main__":
    jobs = dict(negative=negatives, payload=payloads, edits=boundaries,
                timing=timing, long=long_frames)
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=list(jobs) + ["all"])
    args = parser.parse_args()
    for name, job in jobs.items():
        if args.job in ("all", name):
            output = json.dumps(job(), ensure_ascii=False, indent=2)
            (OUT / f"{name}.json").write_text(output + "\n", encoding="utf-8")
