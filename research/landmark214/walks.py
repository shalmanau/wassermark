"""Generate edges in a frozen ruT5 functional graph. No payload input."""

from pathlib import Path
import argparse
import json
from time import perf_counter

from wassermark.meaning_editor import sentences
from research.stress198.generate import Transform


def next_parts(t):
    return [" ".join(s.split()) for a, s in sentences(t)]


def generate(root, out, weights, ct, start, stop, depth):
    model = Transform("rut5", ct / "rut5-ct2", weights / "ru-t5")
    out.mkdir(exist_ok=True, parents=True)
    data = out / f"{start}.jsonl"
    seen = {}

    def add(s, t):
        s = " ".join(s.split())
        assert s not in seen or seen[s] == t, (s, t, seen.get(s))
        seen[s] = t

    if data.exists():
        for r in data.read_text().splitlines():
            add(*json.loads(r))
    t = perf_counter()
    for i in range(start, stop):
        doc = json.loads((root / f"{i}.json").read_bytes())
        reached = set()
        for row in doc["rows"]:
            for v in row["values"]:
                add(v["text"], v["after"])
                reached.add(" ".join(v["text"].split()))
        calls = 0
        with data.open("a") as f:
            for d in range(1, depth):
                reached = {z for source in reached for z in next_parts(seen[source])}
                new = sorted(reached - set(seen))
                print(
                    i,
                    d + 1,
                    len(reached),
                    len(new),
                    round(perf_counter() - t),
                    flush=True,
                )
                for s in new:
                    z = model(s)
                    add(s, z)
                    print(json.dumps([s, z], ensure_ascii=False), file=f, flush=True)
                    calls += 1
        print("ready", i, calls, round(perf_counter() - t), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "out", "weights", "ct"):
        p.add_argument(key, type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--depth", type=int, default=3)
    generate(**vars(p.parse_args()))
