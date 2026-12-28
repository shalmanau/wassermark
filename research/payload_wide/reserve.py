"""S4: select new Tatoeba components. No embeddings or scores are read here."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from research.assignment import prepare
from research.semantic.prepare import m30k
from .pilot import HERE

SEED = 541047
COUNT = 13440
OLD = HERE.parent / "assignment"
IDS = OLD / "ids"


def hashes(s):
    # Test both H5c normalization and words-only after Unicode normalization.
    text = unicodedata.normalize("NFKC", s)
    names = {prepare.norm(text), " ".join(re.findall(r"[^\W\d_]+", text.casefold().replace("ё", "е")))}
    return {hashlib.sha256(name.encode()).digest() for name in names if name}


def prior(root, corpus, fit_hashes):
    blocked, ids = set(), []
    for lang in prepare.LIMITS:
        ref = json.loads((IDS / f"{lang}.json").read_text())
        old = root / f"{lang}.jsonl"
        if prepare.digest(old) != ref["sha256"]:
            raise ValueError(f"{lang}: wrong overlap-check input")
        pairs = np.loadtxt(IDS / f"{lang}.tsv.gz", dtype=np.int64, ndmin=2)
        if lang != "qqp":
            ids.append(pairs.ravel())
        with old.open() as stream:
            for line, pair in zip(stream, pairs, strict=True):
                i, j, x, y = json.loads(line)
                if i != pair[0] or j != pair[1]:
                    raise ValueError("ID manifest mismatch")
                blocked.update(hashes(x))
                blocked.update(hashes(y))
    for _, row in m30k(corpus, "val"):
        for t in row.values():
            blocked.update(hashes(t))
    for k in range(1, 6):
        path = corpus / f"multi30k/data/task2/raw/val.{k}.en.gz"
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                blocked.update(hashes(line))
    extra = fit_hashes.read_bytes()
    expected = json.loads((HERE / "axes.json").read_text())["fit_hashes_sha256"]
    if hashlib.sha256(extra).hexdigest() != expected or len(extra) % 32:
        raise ValueError("unexpected S4b fingerprint file")
    blocked.update(extra[i:i + 32] for i in range(0, len(extra), 32))
    return np.unique(np.concatenate(ids)), blocked


def graph(folder, old_ids):
    for line in (OLD / "tatoeba.sha256").read_text().splitlines():
        expected, file = line.split()
        if prepare.digest(folder / file) != expected:
            raise ValueError(f"wrong Tatoeba archive: {file}")
    links = {}
    for lang in prepare.LIMITS:
        if lang != "qqp":
            p = folder / f"eng-{lang}_links.tsv.bz2"
            links[lang] = pd.read_csv(p, sep="\t", header=None, quoting=csv.QUOTE_NONE,
                                      dtype=np.int32).to_numpy()
    merged = np.concatenate(list(links.values()), axis=0)
    ids = np.unique(merged)
    a, b = np.searchsorted(ids, merged).T
    comp = prepare.components(a, b, len(ids))
    old_index = np.searchsorted(ids, old_ids)
    if not np.array_equal(old_ids, ids[old_index]):
        raise ValueError("the archived graph is incomplete")
    forbidden = set(map(int, comp[old_index]))
    pairs = links["deu"]
    labels = comp[np.searchsorted(ids, pairs[:, 0])]
    if not np.array_equal(labels, comp[np.searchsorted(ids, pairs[:, 1])]):
        raise ArithmeticError("a translation crosses components")
    return pairs, labels, forbidden


def select(folder, old, corpus, fit_hashes):
    old_ids, blocked = prior(old, corpus, fit_hashes)
    pairs, labels, forbidden = graph(folder, old_ids)
    print("Blocked prior components", len(forbidden), flush=True)
    src = prepare.sentences(folder, "eng", set(map(int, pairs[:, 0])))
    dst = prepare.sentences(folder, "deu", set(map(int, pairs[:, 1])))
    used, seen, out, examined = set(), set(), [], 0
    for r in np.random.default_rng(SEED).permutation(len(pairs)):
        examined += 1
        tag = int(labels[r])
        if tag in forbidden or tag in used:
            continue
        i, j = map(int, pairs[r])
        x, y = src.get(i, ""), dst.get(j, "")
        if not prepare.allowed(x, y, set()):
            continue
        a, b = hashes(x), hashes(y)
        names = a | b
        if not a or not b or not a.isdisjoint(b):
            continue
        if not names.isdisjoint(blocked) or not names.isdisjoint(seen):
            continue
        used.add(tag)
        seen.update(names)
        out.append((i, j, x, y))
        if len(out) == COUNT:
            break
    if len(used) != len(out) or not used.isdisjoint(forbidden):
        raise ArithmeticError("source component reuse")
    if not seen.isdisjoint(blocked):
        raise ArithmeticError("text overlap")
    if np.intersect1d(old_ids, np.asarray([row[:2] for row in out])).size:
        raise ArithmeticError("source ID reuse")
    meta = dict(seed=SEED, examined=examined, pairs=len(out), disjoint_components=len(used),
                old_components=len(forbidden), old_hashes=len(blocked), overlap_ids=0,
                overlap_components=0, overlap_hashes=0)
    return meta, out


def save_verified(path, raw):
    if path.exists() and path.suffix == ".gz":
        if gzip.decompress(path.read_bytes()) != gzip.decompress(raw):
            raise ValueError(f"existing artifact differs: {path.name}")
        return
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"existing artifact differs: {path.name}")
    path.write_bytes(raw)


def replay(folder, output):
    """Reconstruct only the chosen texts from the two language archives."""
    meta = json.loads((HERE / "reserve.json").read_text())
    payload = gzip.decompress((HERE / "reserve.tsv.gz").read_bytes())
    if hashlib.sha256(payload).hexdigest() != meta["ids_sha256"]:
        raise ValueError("invalid ID file")
    ids = [tuple(map(int, row.split())) for row in payload.splitlines()]
    src = prepare.sentences(folder, "eng", {i for i, _ in ids})
    dst = prepare.sentences(folder, "deu", {j for _, j in ids})
    texts = [(i, j, src.get(i), dst.get(j)) for i, j in ids]
    raw = "".join(json.dumps(row, ensure_ascii=False) + '\n' for row in texts).encode()
    if hashlib.sha256(raw).hexdigest() != meta["text_sha256"]:
        raise ValueError("selected text changed, restore the pinned archive")
    save_verified(output, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tatoeba", "old", "corpus", "fit_hashes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    meta, out = select(args.tatoeba, args.old, args.corpus, args.fit_hashes)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out).encode()
    public = "".join(f"{row[0]}\t{row[1]}\n" for row in out).encode()
    meta.update(text_sha256=hashlib.sha256(text).hexdigest(),
                ids_sha256=hashlib.sha256(public).hexdigest())
    save_verified(HERE / "reserve.json", (json.dumps(meta, indent=2) + "\n").encode())
    save_verified(HERE / "reserve.tsv.gz", gzip.compress(public, mtime=0))
    save_verified(args.output, text)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
