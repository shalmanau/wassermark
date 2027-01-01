"""Generate a message-independent set of local paraphrases on CPU."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from time import perf_counter
from research.holdout198.cache import documents, fetch
from research.stress198.protocol import digest
from wassermark.meaning_editor import sentences
from wassermark.meaning_native import safe_bank, prepare
from wassermark.meaning_reviewcost import ReviewCost


def pool(text, bank):
    chunks = list(sentences(text))
    starts = [a for a, s in chunks]
    style = ReviewCost(text)
    best = defaultdict(list)
    for e in bank:
        j = bisect_right(starts, e.start) - 1
        if j < 0:
            continue
        pos, source = chunks[j]
        if e.end > pos + len(source):
            continue
        right = e.end - pos
        changed = source[: e.start - pos] + e.text + source[right:]
        if list(sentences(changed)) != [(0, changed)]:
            continue
        price = style.price([e])
        best[j].append((price, changed, e))
    rows = [dict(start=a, values=[dict(text=s, cost=0, edit=None)]) for a, s in chunks]
    order = []
    for j, cells in best.items():
        seen = set()
        for cost, new, e in sorted(cells, key=lambda x: (x[0], x[1])):
            if new in seen:
                continue
            seen.add(new)
            order.append((len(seen), cost, j, new, e))
            if len(seen) == 3:
                break
    for rank, cost, j, new, e in sorted(order, key=lambda x: x[:4])[:56]:
        rows[j]["values"].append(dict(text=new, cost=cost, edit=asdict(e)))
    return rows


def generate(probe, weights, ct, cache, out, start, stop):
    from research.stress198.generate import Transform

    engine = Transform("rut5", ct / "rut5-ct2", weights / "ru-t5")
    out.mkdir(exist_ok=True, parents=True)
    data = out / "local.jsonl"
    known = {}
    for path in (cache, data):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            item = json.loads(line)
            known[item["input"]] = item["rut5"]
    added = 0
    start_time = perf_counter()
    with data.open("a") as f:
        for i, did, n, text in documents(probe / "test.jsonl", start, stop, [1000]):
            raw, _ = fetch(probe / "cache" / "1000" / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            options = pool(text, bank)
            jobs = [(v, digest(v["text"])) for r in options for v in r["values"]]
            print(
                "planned",
                i,
                len(options),
                len(jobs),
                sum(k not in known for v, k in jobs),
                flush=True,
            )
            for v, key in jobs:
                if key not in known:
                    known[key] = engine(v["text"])
                    print(
                        json.dumps(
                            {"input": key, "rut5": known[key]}, ensure_ascii=False
                        ),
                        file=f,
                        flush=True,
                    )
                    added += 1
                v["after"] = known[key]
            row = dict(index=i, id=did, text=text, rows=options)
            (out / f"{i}.json").write_text(json.dumps(row, ensure_ascii=False))
            print("ready", i, added, round(perf_counter() - start_time, 3), flush=True)
    (out / f"model{start}.json").write_text(
        json.dumps({"sha": engine.files, "counts": engine.counts}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("probe", "weights", "ct", "cache", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=20)
    generate(**vars(p.parse_args()))
