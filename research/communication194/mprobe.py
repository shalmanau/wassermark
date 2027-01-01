import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from research.communication194.geometry import records
from research.communication194.mwriter import alternatives, write
from research.meaning_native.experiment import trials
from wassermark.meaning_orbit import Channel, COLUMNS, SIZE, _errors, fold, symbols
from wassermark.meaning_text import _pieces


def exercise():
    assert len(_errors()) == 1 + SIZE * (SIZE - 1) // 2
    word = Channel().frame(0x9BE54001)
    for x in COLUMNS:
        for y in COLUMNS:
            assert Channel().decode(word ^ x ^ y) == (0x9BE54001, x != y)


def run(source, cache, out, budget):
    exercise()
    rows = {}
    for item, bank in records(source, cache):
        did = item["id"]
        msg = int(dict(trials(did))["raw0"], 16)
        text = item["text"]
        features = alternatives(text, bank)
        rows[did] = {}
        for bits, guard in [(16, 9), (24, 9), (32, 9), (32, 0)]:
            channel = Channel(bits, guard)
            target = msg & ((1 << bits) - 1)
            start = perf_counter()
            result = write(text, features, channel, target, budget)
            seconds = round(perf_counter() - start, 5)
            if result:
                seq = tuple(symbols(_pieces(result.text)))
                assert channel.decode(fold(reversed(seq))) == (target, False)
                for i in range(len(seq)):
                    for seq2 in (
                        seq[:i] + seq[i + 1 :],
                        seq[:i] + (99,) + seq[i + 1 :],
                        seq[:i] + (73,) + seq[i:],
                    ):
                        assert channel.decode(fold(seq2))[0] == target
            rows[did][f"{bits}+{guard}"] = dict(
                edits=len(result.edits) if result else 0, seconds=seconds
            )
    for label in next(iter(rows.values())):
        cells = [v[label] for v in rows.values()]
        ok = [r["edits"] for r in cells if r["edits"]]
        print(
            label,
            len(ok),
            median(ok) if ok else "-",
            round(sum(r["seconds"] for r in cells), 3),
            flush=True,
        )
    out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("source", "cache", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--budget", type=int, default=18)
    run(**vars(p.parse_args()))
