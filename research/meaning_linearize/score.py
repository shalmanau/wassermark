"""Evaluate both directions of ruT5 locally. Preserve scores of identical pairs."""
import argparse
import json
from pathlib import Path
import time

from research.meaning_permute.fluency import conditional
from .review import read
from .train import dump


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "pilot", "pairs", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--prior", type=Path, action="append", default=[])
    opt = cli.parse_args()
    rows = read(opt.pairs, opt.pilot)
    scores = {}
    for path in opt.prior:
        scores.update(json.loads(path.read_bytes()))
    pending = [row for row in rows if row["id"] not in scores]
    start = time.process_time()
    print("new", len(pending), flush=True)
    if pending:
        for i, (name, result) in enumerate(conditional(pending, opt.model, opt.tokenizer)):
            scores[name] = result
            if (i+1) % 25 == 0:
                print(i+1, round(time.process_time()-start,2), flush=True)
    dump(opt.output, {r["id"]:scores[r["id"]] for r in rows})
    print("total",len(rows),round(time.process_time()-start,2))
