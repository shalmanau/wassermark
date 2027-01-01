"""Apply the S198 review and natural-edit protocol to both local writers."""

import argparse
from pathlib import Path
from research.holdout198.cache import documents
from research.holdout198.panels import assign, digest
from research.holdout198.report import load


def run(root, out, masked, seed):
    texts = {}
    versions = dict(local={}, comparison={}, masked={})
    for i, did, _, text in documents(root / "test.jsonl", 80, 160, [1000]):
        texts[did] = text
        row = load(out / f"{i}-1000-main.metrics")
        assert row["id"] == did and row["sha"] == digest(text)
        for group, name in (("local", "release"), ("comparison", "old")):
            trial = row["trials"][name]
            if trial["clean"] == "ok":
                z = (out / f"{did}-1000-{name}.txt").read_text()
                assert digest(z) == trial["sha"]
                versions[group][did] = z
    assign(texts, versions, masked, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "out", "masked"):
        p.add_argument(arg, type=Path)
    p.add_argument("--seed", type=int, default=211416)
    run(**vars(p.parse_args()))
