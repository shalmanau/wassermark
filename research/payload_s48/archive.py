"""Signal-only illustration on the public S38-G answers. No alternate generations."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.payload_boundary import reader as s38
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from .code import LAW, MASK, W, index, project, read


def pilot(tok, repeats=16):
    path = Path(__file__).parents[1]/"payload_boundary"/"gpu_answers.json"
    old = s38.Double()
    result = []
    for item in json.loads(path.read_bytes())["answers"]:
        b, m, source = item["bits"], item["payload"], item["source"]
        if not b:
            continue
        model = ProsePayload(tok, s38.secret(380501+source))
        layout = s38.layout(tok, item["text"])
        first, signal = s38.read(model, layout, old, truth=(b, m))
        last, _ = s38.read(model, s38.layout(tok, item["natural"]), old)
        x, h = model.encoders[b].tables(layout.counts)
        z = x[layout.head].astype(np.uint8) ^ project(h[layout.head], m)
        s, high = map(int, (W[z].sum(), W[z].max()))
        assert s == signal["sum_head"]
        row = dict(id=source, bits=b, words=layout.wc, n=len(z), quality=item["grade"] == "1111",
                   s=s, max_score=high)
        for level in (.01, .001):
            def ok(views):
                y = select(views["H"], alpha=level)
                return y.detected and y.bits == b and y.value == m

            limits = LAW.threshold_bounds(len(z), b, level, s, high)
            rng = np.random.default_rng([484801, b, source])
            emitted = certified = wrong = 0
            for _ in range(repeats):
                rows = rng.integers(MASK+1, size=(len(z), 5))
                base = z ^ project(rows, index(b, m))
                hit = read(base, rows, level)
                match = hit.detected and hit.bits == b and hit.value == m
                wrong += int(hit.detected and not match)
                emitted += int(match)
                certified += int(match and hit.certified)
                if hit.witness is not None:
                    i, y = hit.witness
                    base[i] = y
                    changed = read(base, rows, level, certify=False)
                    assert not changed.detected or (hit.bits, hit.value) != (changed.bits, changed.value)
            row[str(level)] = dict(old_clean=ok(first), old_pair=ok(first) and ok(last),
                                   cutoff=LAW.cutoff(len(z), b, level), clean=emitted,
                                   wrong=wrong, certified=certified,
                                   **{k: float(v) for k, v in limits.items()})
        result.append(row)
    summary = []
    for level in ("0.01", "0.001"):
        for b in (8, 16):
            rows = [r for r in result if r["bits"] == b]
            assert len(rows) == 12
            fields = ("old_clean", "old_pair", "clean_low", "clean_high", "robust_low",
                      "robust_high", "clean", "wrong", "certified")
            summary.append(dict(alpha=level, bits=b, n=len(rows),
                                strict=sum(r["quality"] for r in rows),
                                strict_upper=sum(r[level]["robust_high"]*r["quality"] for r in rows),
                                **{k: sum(r[level][k] for r in rows) for k in fields}))
    return dict(repeats=repeats, summary=summary, rows=result)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("tok")
    arg.add_argument("output", type=Path)
    opt = arg.parse_args()
    out = pilot(vocabulary(opt.tok))
    print(json.dumps(out["summary"], indent=2))
    opt.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
