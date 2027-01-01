"""Cross-check word order fluency against Qwen3 on short matched windows."""

from pathlib import Path
import sys
import json
from time import perf_counter
from .score import excerpts
from research.meaning_permute.fluency import causal


def score(model, examples, out):
    rows = list(map(json.loads, examples.read_text().splitlines()))
    pairs = []
    for i, r in enumerate(rows):
        x, y = excerpts(r, 6)
        pairs.append({"id": i, "from": x, "to": y})
    tic = perf_counter()
    with out.open("w") as stream:
        for i, (l, r) in causal(pairs, model):
            print(json.dumps([i, l, r]), file=stream)
            if i % 20 == 0:
                stream.flush()
                print(i, round(perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
