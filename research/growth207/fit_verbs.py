"""Corpus-side witnesses of participial clauses and finite relatives."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from wassermark.meaning_syntax import _morphology


def fit_verbs(folder: Path) -> None:
    vocab = json.loads((folder / "vocab.json").read_text())
    morph = _morphology()
    forms = []
    for w in vocab:
        possible = {}
        if re.fullmatch("[а-яё]+", w):
            for parse in morph.parse(w):
                tag = parse.tag
                if parse.is_known and tag.POS in {"PRTF", "PRTS", "VERB"}:
                    possible[parse.normal_form.replace("ё", "е")] = tag.POS
                if parse.score < .05:
                    break
        forms.append(possible)
    seq = array("H")
    with (folder / "corpus.bin").open("rb") as file:
        seq.fromfile(file, (folder / "corpus.bin").stat().st_size // 2)
    comma = vocab.index(",")
    relative = {vocab.index(v) for v in ("который", "которая", "которое", "которые")}
    aux = {vocab.index(v) for v in ("был", "была", "было", "были")}
    counts = [Counter(), Counter()]
    for i, t in enumerate(seq):
        if t != comma or i + 3 >= len(seq):
            continue
        if seq[i + 1] in relative:
            mode = 1
            clause = forms[seq[i + 3] if seq[i + 2] in aux else seq[i + 2]]
            pos = "PRTS" if seq[i + 2] in aux else "VERB"
        else:
            mode = 0
            clause = forms[seq[i + 1]]
            pos = "PRTF"
        for lemma, tag in clause.items():
            if tag == pos:
                counts[mode][lemma] += 1
    common = counts[0].keys() & counts[1].keys()
    table = {lemma: [c[lemma] for c in counts] for lemma in common}
    print("counts", [sum(c.values()) for c in counts], "shared lemmas", len(table))
    with gzip.open(folder / "verbs.json.gz", "wt", encoding="utf-8") as file:
        json.dump(table, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    fit_verbs(**vars(cli.parse_args()))
