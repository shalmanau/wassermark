"""Measure projections of local orders in Russian UD r2.16 training trees only."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import resource
import time

from wassermark.meaning_linearize import _Node, _VERSION, _observe

TRAIN = {
    "ru_gsd-ud-train.conllu": "0ae33a4bbda12697e2eb0a32af4971bda73af5852c8521744a974a316c02bab5",
    "ru_syntagrus-ud-train-a.conllu": "f86eae57ebdcb72cc3f5be5348dda6cdfcac228dc44ec4ce975d960e2152e386",
    "ru_syntagrus-ud-train-b.conllu": "eebf8637c0ec6bed2ab059bcb663c20e4af8f71646fdb2f2f1c58834a65bb553",
    "ru_syntagrus-ud-train-c.conllu": "231b53b3321b7d6940125e38203217cb84152fc51040d310db1a5104b197f372",
}


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def trees(directory, stem):
    path = directory/stem
    if not path.is_file():
        path = path.with_suffix(".conllu.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    nodes = []
    with opener(path, "rb") as stream:
        for raw in stream:
            digest.update(raw)
            if raw.startswith(b"#"):
                continue
            if not raw.strip():
                if nodes:
                    yield tuple(nodes)
                nodes.clear()
                continue
            fields = raw.decode("utf-8").split("\t")
            if not fields[0].isdigit():
                continue
            if int(fields[0]) != len(nodes)+1:
                raise ValueError(f"Bad token order in {path}")
            nodes.append(_Node(fields[1], fields[2].casefold(), fields[3], fields[5],
                               int(fields[6])-1, fields[7], fields[2][:1].isupper()))
    if nodes:
        yield tuple(nodes)
    if digest.hexdigest() != TRAIN[stem]:
        raise ValueError(f"Unexpected UD release: {path}")


def train(directory):
    tables = [Counter() for _ in range(6)]
    sources = {}
    for stem in TRAIN:
        n = tokens = 0
        for tree in trees(directory, stem):
            n += 1
            tokens += len(tree)
            _observe(tables, tree)
        sources[stem] = dict(trees=n, tokens=tokens, sha256=TRAIN[stem])
        print(stem, n, tokens, [len(t) for t in tables], round(time.process_time(), 2), flush=True)
    stats = dict(sources=sources, entries=[len(t) for t in tables],
                 observations=[sum(t.values()) for t in tables])
    normalized = [{k: v for k,v in sorted(t.items()) if v >= 2 or i in (0, 3, 5)}
                  for i,t in enumerate(tables)]
    profile = dict(version=_VERSION, sources=TRAIN, tables=normalized)
    stats["kept"] = [len(t) for t in normalized]
    return profile, stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "model", "stats"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    start = time.process_time()
    profile, stats = train(opt.directory)
    raw = json.dumps(profile, separators=(",", ":"), ensure_ascii=False).encode()
    opt.model.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    stats.update(uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                 bytes=opt.model.stat().st_size, seconds=round(time.process_time()-start, 3),
                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(opt.stats, stats)
    print(stats)
