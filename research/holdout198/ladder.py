"""Fresh S205 transmission trials with the previously frozen inner dictionary."""

from pathlib import Path
from statistics import median
from random import Random
import argparse
import json

from research.holdout198.cache import documents, fetch
from research.holdout198.attacks import local
from research.ladder205.probe import Inner, decode, encode, local_options, COLUMNS, fold
from wassermark.meaning_native import safe_bank, prepare
from wassermark.meaning_text import _pieces, apply


def run(root, dest):
    rows = []
    for i, did, n, text in documents(root / "test.jsonl", 0, 80, [1000]):
        edits, _ = fetch(root / "cache" / str(n) / (did + ".json"), text)
        bank = safe_bank(text, prepare(text, edits))
        p = _pieces(text)
        pr = Inner(p, "N")
        state = local_options(text, bank, p, tuple(pr.symbols()), pr, COLUMNS, fold)
        data = int.from_bytes(Random(154000 + int(did)).randbytes(4), "big") % 65536
        row = dict(id=did, choices={})
        for d in (0, 1, 2):
            q = encode(text, state, 16, data, d, 17, True)
            if not q:
                continue
            t, ops = q
            assert decode(t, "N", 16) == data
            cell = {"changes": len(ops)}
            attacks = local(t, did)
            rest = list(ops)
            del rest[Random(198781 + int(did)).randrange(len(rest))]
            attacks["undo"] = apply(text, rest)
            for k, changed in attacks.items():
                z = decode(changed, "N", 16)
                cell[k] = "ok" if z == data else ("wrong" if z is not None else "miss")
                if d == 2 or (d == 1 and k == "group"):
                    assert z == data
            row["choices"][str(d)] = cell
        rows.append(row)
        print(i, flush=True)
    dest.write_text(json.dumps(rows, indent=2) + "\n")
    for d in ("0", "1", "2"):
        success = [r["choices"][d] for r in rows if d in r["choices"]]
        print(
            d,
            len(success),
            median(x["changes"] for x in success),
            *(
                sum(x[a] == "ok" for x in success)
                for a in ("word", "drop", "group", "undo")
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    run(**vars(p.parse_args()))
