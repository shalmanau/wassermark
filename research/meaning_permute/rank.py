"""Apply the S93 order preference head to the frozen S90 transfer set."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .pilot import dump


def evaluate(base, weights, rows):
    from research.meaning_ranking.eval import Ranker, focus, score, tokenizer, torch

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != (
            "e54ac1a8dc17fdab05c6aef898a1257b52f4f734e671d1242379bf8a08711172"
        ):
            raise ValueError("Unexpected S93 checkpoint")
    torch.set_num_threads(1)
    net = Ranker(base)
    net.restore(weights)
    net.eval()
    tok = tokenizer(base)
    ru = [r for r in rows if r["doc"].startswith("ru-")]
    start = perf_counter()
    outputs = score(net, tok, [focus(r["from"], r["to"], 0) for r in ru])
    print(len(outputs), round(perf_counter()-start, 3))
    return dict(zip([r["id"] for r in ru], outputs, strict=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "weights", "pairs", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    dump(args.output, evaluate(args.base, args.weights, json.loads(args.pairs.read_bytes())))
