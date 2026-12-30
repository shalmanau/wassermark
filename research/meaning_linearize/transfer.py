"""Non-overlapping sequential blocks of Russian UD development documents."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .pilot import inputs
from .train import dump, TRAIN


DEV = {
    "ru_syntagrus-ud-dev.conllu": "10cb007b7d21fb1a557ae3399a28a8312ccab52265c958b2fbefaf04f6337a56",
    "ru_gsd-ud-dev.conllu": "e3e3d4e8d1d7544e531b2b81ae64257efacc97f93276ce6d2ce52fd1de052fa2",
}


def source(folder, name, expected):
    path = folder / name
    if not path.exists():
        path = path.with_suffix(".conllu.gz")
    digest = sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            if line.startswith(b"# text = "):
                yield line.decode("utf-8").partition(" = ")[2].strip()
    if expected and digest.hexdigest() != expected:
        raise ValueError(f"Unexpected data file: {path}")


def key(text):
    return "".join(re.findall(r"\w+",text.casefold().replace("ё","е")))


def collect(directory, tests, destination, manifest, corpora):
    seen = {key(t) for _,_,sentences in inputs(corpora) for t in sentences}
    for name,digest in TRAIN.items():
        seen.update(key(t) for t in source(directory, name, digest))
    unused = {}
    for stem in DEV:
        name = stem.replace("-dev.","-test.")
        raw = (tests/name).read_bytes()
        unused[name] = sha256(raw).hexdigest()
        seen.update(key(t) for t in source(tests, name, unused[name]))
    output = {"A": [], "B": [], "C": []}
    skipped = Counter()
    for name,digest in DEV.items():
        corpus = name.split("-")[0][3:]
        entries = []
        for text in source(directory,name,digest):
            if key(text) in seen:
                skipped[corpus] += 1
                continue
            seen.add(key(text))
            entries.append(text)
        subsets = {"B": entries}
        if corpus == "syntagrus":
            if len(entries) < 3100:
                raise ValueError("Insufficient independent texts")
            subsets = {"A":entries[:900], "B":entries[900:3100], "C":entries[3100:6100]}
        for split, rows in subsets.items():
            output[split].extend(dict(id=f"{split}-{corpus}-{i//25:03d}", family=corpus,
                                      units=rows[i:i+25]) for i in range(0,len(rows),25))
    result = dict(omitted=unused, skipped=dict(skipped), splits={})
    for split, rows in output.items():
        path = destination/(split+".json")
        dump(path,rows)
        result["splits"][split] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                        blocks=len(rows), sentences=sum(len(x["units"]) for x in rows))
    dump(manifest,result)


if __name__ == "__main__":
    collect(*map(Path,sys.argv[1:5]), list(map(Path,sys.argv[5:])))
