import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import sentences
from wassermark.meaning_native import _span_key, prepare
from wassermark.meaning_syntax import _TOKEN, _load, parse_session
from wassermark.meaning_text import Edit

from .order import propose


def run(root, output, subset, bank, *, broad=False):
    folder = root / "runtime"
    before = _load("ru", (folder / "parser").resolve())
    output.mkdir(exist_ok=True, parents=True)
    stats = []
    ctx = []
    for i, d in enumerate(map(json.loads, (root / (subset + ".jsonl")).open())):
        did = d["id"]
        t = d["text"]
        with parse_session():
            for _, s in sentences(t):
                if 10 <= len(s) <= 1100 and 4 <= len(seq := tuple(_TOKEN.findall(s))) <= 100:
                    before.parse(seq)
            then = time.monotonic()
            proposals = list(
                propose(t, folder, output / "order.json.gz", pilot=0.25 if broad else None)
            )
            duration = time.monotonic() - then
        scores = {e: dist for e, dist in proposals}
        raw = [
            Edit(**e)
            for v in json.loads((root / bank / (did + ".bank")).read_bytes()).values()
            for e in v
        ]
        prior = prepare(t, raw)
        found = {_span_key(t, e) for e in prior}
        candidates = [e for e in scores if _span_key(t, e) not in found]
        merged = prepare(t, raw + candidates)
        applied = [e for e in candidates if _span_key(t, e) in {_span_key(t, f) for f in merged}]
        gain = bound(t, merged) - bound(t, prior)
        print(i, did, len(scores), len(applied), round(gain, 2), round(duration, 3), flush=True)
        stats.append(dict(id=did, n=len(scores), new=len(applied), gain=gain, seconds=duration))
        for e in applied:
            ctx.append(
                dict(
                    id=did,
                    **asdict(e),
                    p=scores[e],
                    window=(
                        t[max(0, e.start - 57) : e.start]
                        + "["
                        + t[e.start : e.end]
                        + " → "
                        + e.text
                        + "]"
                        + t[e.end : e.end + 57]
                    ).replace("\n", " "),
                )
            )
    (output / (subset + ".json")).write_text(json.dumps(ctx, ensure_ascii=False))
    (output / (subset + ".metrics")).write_text(json.dumps(stats))
    print(
        len(ctx),
        Counter(a["kind"] for a in ctx),
        "median",
        median(s["gain"] for s in stats),
        "mean",
        mean(s["gain"] for s in stats),
        "seconds",
        median(s["seconds"] for s in stats),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:5], broad="--broad" in sys.argv[5:])
