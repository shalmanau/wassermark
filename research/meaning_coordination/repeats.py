"""Secondary raw1/raw2 trials. Each document is still one sampling unit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.meaning_coordination.evaluate import _delivery, pools
from research.meaning_native.experiment import Receiver, trials
from wassermark.meaning_native import prepare


def _check(row, folder, models, receiver):
    did, text = row["id"], row["text"]
    plain, arms = pools(row, models, folder)
    scores = {"id": did}
    for arm, pool in arms:
        bank = prepare(text, plain + pool)
        results = []
        for name, message in trials(did):
            if name not in ("raw1", "raw2"):
                continue
            result = _delivery(text, bank, message, receiver, set())
            assert result["wrong"] == 0
            assert result["retyped"] == result["exact"]
            assert result["refused"] + result["exact"] == 1
            results.append(result["exact"])
        assert len(results) == 2
        scores[arm] = results
    return scores


def evaluate(args):
    rows = []
    receiver = Receiver()
    try:
        for path, bank in args.data:
            for line in path.read_bytes().splitlines():
                result = _check(json.loads(line), bank, args.models, receiver)
                rows.append(result)
                print(path.name, result["id"], result["expanded"], flush=True)
    finally:
        receiver.close()
    output = {"trials": ["raw1", "raw2"], "rows": rows}
    args.out.write_text(json.dumps(output, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--data", nargs=2, action="append", type=Path, required=True, metavar=("JSONL", "BANK")
    )
    evaluate(p.parse_args())
