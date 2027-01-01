"""Complete earlier edge sets without disturbing the primary generation files."""

from pathlib import Path
import json
import argparse
from time import perf_counter
from .walks import next_parts
from research.mixtures212.probe import article
from research.stress198.generate import Transform


def run(root, archive, models, ct, start, stop, depth):
    model = Transform("rut5", ct / "rut5-ct2", models / "ru-t5")
    seen = {}

    def add(s, t):
        s = " ".join(s.split())
        assert s not in seen or seen[s] == t
        seen[s] = t

    tick = perf_counter()
    for i in range(start, stop):
        doc = article(root, i)
        reached = set()
        for row in doc["rows"]:
            for v in row["values"]:
                add(v["text"], v["after"])
                reached.add(" ".join(v["text"].split()))
        data = archive / f"more{i}.jsonl"
        for path in (archive / f"{i // 5 * 5}.jsonl", data):
            if path.exists():
                for line in path.read_bytes().split(b"\n")[:-1]:
                    add(*json.loads(line))
        with data.open("a") as out:
            for d in range(1, depth):
                reached = {z for source in reached for z in next_parts(seen[source])}
                new = sorted(reached - set(seen))
                print(
                    i,
                    d + 1,
                    len(reached),
                    len(new),
                    round(perf_counter() - tick),
                    flush=True,
                )
                for s in new:
                    z = model(s)
                    add(s, z)
                    print(json.dumps([s, z], ensure_ascii=False), file=out, flush=True)
        print("ready", i, round(perf_counter() - tick), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "models", "ct"):
        p.add_argument(k, type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--depth", type=int, default=10)
    run(**vars(p.parse_args()))
