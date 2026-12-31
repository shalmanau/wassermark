"""Stratified secondary training sample with low and high lexical priors."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import time

from wassermark.meaning_substitute import _load, _options, _context, _key, _safe
from .samples import material


def sample(wiki, bank, g, used, limits=(2100, 700, 400)):
    rng = random.Random(15405)
    docs = list(material(wiki))
    rng.shuffle(docs)
    selected = []
    seen = set()
    counts = Counter()
    bins = Counter()
    for doc in docs:
        if doc["id"] in used or len(doc["text"]) < 500:
            continue
        ops = list(_options(doc["text"][:6000], bank, g, floor=-10))
        rng.shuffle(ops)
        taken = 0
        for o in ops:
            if taken >= 20:
                break
            key = _key(o)
            ctx = o.old, o.new, o.left, o.right
            strata = int(o.edge.trust < 1.50) + int(o.edge.trust < 0.75)
            if (
                bins[strata] >= limits[strata]
                or ctx in seen
                or counts[key] >= 35
                or len(" ".join(o.left + o.right)) < 15
                or not _safe(o, g)
            ):
                continue
            c = _context(bank, o)
            if strata:
                boundary = sum(y > 0 for u, v, x, y in c)
                if (boundary == 0 and o.edge.prior < 0.75) or (
                    strata == 2 and boundary < 2
                ):
                    continue
                if len(o.old) < 3 and len(o.new.split()) > 1 and rng.random() < 0.90:
                    continue
            bins[strata] += 1
            seen.add(ctx)
            counts[key] += 1
            taken += 1
            selected.append((doc["id"], o, c))
            if len(selected) == sum(limits):
                rng.shuffle(selected)
                print("strata", bins, len(counts))
                return selected
    raise RuntimeError("training pool smaller than planned")


def main():
    from wassermark.meaning_graph import Graph

    cli = argparse.ArgumentParser()
    for name in ("graph", "asset", "wiki", "previous", "output"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    t = time.monotonic()
    bank = _load(opt.asset)
    used = {json.loads(s)["id"] for s in opt.previous.read_text().splitlines()}
    data = sample(opt.wiki, bank, Graph(opt.graph), used)
    print(len(data), round(time.monotonic() - t, 2), flush=True)
    identity = json.dumps(
        [(d, o.start, o.old, o.new) for d, o, c in data], ensure_ascii=False
    )
    sample_hash = sha256(identity.encode()).hexdigest()
    if (
        sample_hash
        != "516a64f0899523d3ad2beca0ad8ed52ad8eb5a51c93f41564841f4223c4fb261"
    ):
        raise ValueError(
            f"Training windows do not match annotations, digest {sample_hash}"
        )
    print("sample", sample_hash, flush=True)
    with (opt.output / "windows.txt").open("w", encoding="utf-8") as f:
        for i, (doc, o, c) in enumerate(data):
            print(
                i,
                " ".join(o.left[-4:]),
                f"{o.old}→{o.new}",
                " ".join(o.right[:4]),
                file=f,
            )
    with (opt.output / "train.jsonl").open("w", encoding="utf-8") as f:
        for doc, o, c in data:
            item = dict(id=doc, op=asdict(o), context=c, scores=[])
            print(json.dumps(item, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
