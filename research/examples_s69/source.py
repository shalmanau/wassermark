"""Rebuild names.csv from the three local reference files described in DATA.md."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET


HASHES = {
    "wiki.tsv": "6daa180971182d2fad74141a2869634da69672ee134d002db3f3b841de23542b",
    "pubchem.json": "72172d545a82477cc17e8055182ee3c98ed786361def98fe6c42b98c398015a6",
    "table.pdf": "ef6ca2f6d46554f96e30ad3a60693d6630fe45ad81ce83cb14e508c6cbb7d3b3",
}


def build(folder, target, strict=True):
    """The SPARQL response was XML even though format=tsv was requested."""
    for name, digest in HASHES.items():
        if strict and hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} has changed")
    wiki = defaultdict(list)
    for row in ET.parse(folder / "wiki.tsv").getroot().findall(".//{*}result"):
        x = {k.attrib["name"]: k[0].text for k in row}
        wiki[int(float(x["z"]))].append((x["el"].split("/")[-1], x["elLabel"]))
    table = subprocess.check_output(["pdftotext", "-raw", folder / "table.pdf", "-"], text=True)
    pub = json.loads((folder / "pubchem.json").read_text())["Table"]["Row"]
    out = {int(z): (sym, en) for z, sym, en in re.findall(
        r"(?m)^([0-9]+)\n([A-Z][a-z]?)\n([a-z]+)", table)}
    assert len(out) == len(pub) == 118
    with target.open("w", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(("num", "qid", "symbol", "en", "ru"))
        for i in range(1, 119):
            assert len(wiki[i]) == 1
            qid, ru = wiki[i][0]
            z, sym, en = pub[i - 1]["Cell"][:3]
            assert int(z) == i
            assert out[i] == (sym, {"aluminum":"aluminium", "cesium":"caesium"}.get(
                en.lower(), en.lower()))
            w.writerow((i, qid, sym, out[i][1], ru.lower()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--refreshed", action="store_true")
    args = p.parse_args()
    build(args.folder, args.csv, not args.refreshed)
