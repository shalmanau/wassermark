"""Audit exact normalized development/transfer overlap after fitting, with no refit."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from research.meaning_constructions.evidence import observations
from .census import dump, norm
from .pilot import inputs


def key(text):
    return sha256(" ".join(norm(text).split()).encode()).digest()


def audit(train, docs):
    probes = defaultdict(list)
    for doc in docs:
        for i, sentence in enumerate(doc["sentences"]):
            probes[key(sentence)].append((doc["id"], i))
    counts = {"original": Counter(), "translated": Counter()}
    for x, y, _ in observations(train):
        for text, kind in ((x, "original"), (y, "translated")):
            if key(text) in probes:
                counts[kind].update(probes[key(text)])
    return dict(n=sum(map(len, probes.values())), unique=len(probes), matches={
        kind: [dict(doc=k[0], index=k[1], n=v) for k,v in sorted(group.items())]
        for kind, group in counts.items()
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("corpora", type=Path, nargs="+")
    opt = cli.parse_args()
    result = audit(opt.train, inputs(opt.corpora))
    dump(opt.output, result)
    print(result)
