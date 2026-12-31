"""Build local diagnostics with no external API. Measures single proposals only."""

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import time

from wassermark.meaning_substitute import _load, _options, _scores, _context


def main():
    cli = argparse.ArgumentParser()
    for arg in ("folder", "asset", "articles", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--unrated", action="store_true")
    cli.add_argument("--floor", type=float, default=1.5)
    cli.add_argument("--window", type=int, default=5)
    args = cli.parse_args()
    t = time.monotonic()
    bank = _load(args.asset)
    from wassermark.meaning_models import Models

    model = Models(args.folder, threads=1)
    print("loaded", round(time.monotonic() - t, 2), flush=True)
    with args.output.open("w") as f:
        for i, line in enumerate(args.articles.read_text().splitlines()):
            t = time.monotonic()
            doc = json.loads(line)
            options = list(
                _options(
                    doc["text"],
                    bank,
                    model.graph,
                    floor=args.floor,
                    unrated=args.unrated,
                )
            )
            ctx = [_context(bank, o) for o in options]
            scores = _scores(model, options, args.window)
            for op, c, sc in zip(options, ctx, scores, strict=True):
                row = dict(id=doc["id"], op=asdict(op), context=c, scores=sc)
                print(json.dumps(row, ensure_ascii=False), file=f)
            f.flush()
            print(
                i, doc["id"], len(options), round(time.monotonic() - t, 2), flush=True
            )


if __name__ == "__main__":
    main()
