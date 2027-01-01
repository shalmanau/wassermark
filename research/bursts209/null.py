"""Fresh false positive control of the published decoder with and without bursts."""

from pathlib import Path
from hashlib import sha256
from time import perf_counter
from statistics import median
import argparse
import json

from research.holdout198.nulltest import eligible, label, score
from wassermark.meaning_channel import recover
from wassermark.meaning_burst import receive


def run(dump, dest):
    recs = []
    sig = sha256()
    for i, (did, n, t) in enumerate(eligible(dump, set(), 20000, 10000)):
        sig.update((did + "\n").encode())
        a = label(recover(t))
        tick = perf_counter()
        b = label(receive(t))
        recs.append(
            dict(
                id=did,
                n=n,
                previous=a,
                release=b,
                ms=round(1000 * (perf_counter() - tick), 4),
            )
        )
        if not i % 500:
            print(i, flush=True)
    summary = {"ids_sha256": sig.hexdigest(), "n": len(recs)}
    for k, data in [
        ("main", recs[:20000]),
        ("long", [r for r in recs if r["n"] == 1000][:10000]),
    ]:
        summary[k] = {
            "old": score(data, "previous"),
            "release": score(data, "release"),
            "median_ms": median(r["ms"] for r in data),
            "changes": [
                [r["id"], r["previous"], r["release"]]
                for r in data
                if r["release"] != r["previous"]
            ],
        }
        print(k, summary[k]["release"]["confirmed"])
    dest.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dump", type=Path)
    p.add_argument("dest", type=Path)
    run(**vars(p.parse_args()))
