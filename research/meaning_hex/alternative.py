"""Exploratory comparison from LENGTH.md. Activate a single length only."""

import json
from pathlib import Path
import sys

from .channel import Hex
from .measure import baseline, summarize, trial
from .rank import HERE, inputs, profile


def run(work):
    banks = inputs(work)
    main = json.loads((HERE / "result.json").read_bytes())
    assert main["length"] == 127
    length = 248
    rank = profile(length, banks)
    codec, reader = Hex(length), Hex(length)
    before = baseline(work, reader)
    previous = {(r["id"], r["message"]): r for r in before}
    rows = []
    for prior in main["trials"]:
        name, msg = prior["id"], prior["message"]
        current = trial(name, banks[name], msg, codec, reader, previous.get((name, msg)))
        assert current["old"] == prior["old"]
        rows.append(current)
        print(name, msg, current["old"], current.get("reason", "H1"), flush=True)
    summary = summarize(rows, before)
    print(summary)
    return dict(length=length, rank=rank, summary=summary, trials=rows, web140=before)


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    (HERE / "alternative.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
