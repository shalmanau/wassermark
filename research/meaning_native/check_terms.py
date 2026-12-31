"""Estimate the incremental cost of guarding rare terms in development."""

from pathlib import Path
from statistics import median, mean
import sys, json
from wassermark import meaning_substitute as sub
from wassermark.meaning_native import prepare
from wassermark.meaning_text import Edit
from wassermark.meaning_boundary import bound


def run(root):
    folder = root / "runtime"
    out = {}
    for source, cached in [("dev", "v4"), ("wiki-extra", "wiki-a"), ("gazeta", "news-a")]:
        rows = []
        for d in map(json.loads, (root / (source + ".jsonl")).open()):
            t = d["text"]
            pools = json.loads((root / cached / (d["id"] + ".bank")).read_bytes())
            rest = [Edit(**e) for name, v in pools.items() if name != "substitute" for e in v]
            a, b = (sub.edits(t, folder, minimum=0.70, careful=flag) for flag in (False, True))
            old, new = (bound(t, prepare(t, rest + extra)) for extra in (a, b))
            rows.append(dict(id=d["id"], before=len(a), after=len(b), lost=round(old - new, 3)))
        out[source] = rows
        print(
            source,
            sum(x["before"] - x["after"] for x in rows),
            median(x["lost"] for x in rows),
            round(mean(x["lost"] for x in rows), 3),
            flush=True,
        )
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]))))
