"""Estimate local year evidence for short historical passives with and without быть."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from wassermark.meaning_syntax import _morphology

from .grammar import _MONTH

_GEN = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()


def timing(folder):
    vocab = json.loads((folder / "vocab.json").read_text())
    morph = _morphology()
    forms = {}
    for i, word in enumerate(vocab):
        if not re.fullmatch("[а-яё]+", word):
            continue
        p = morph.parse(word)[0]
        if p.is_known and {"PRTS", "perf", "pssv"} <= p.tag.grammemes:
            forms[i] = p.normal_form.replace("ё", "е")
    seq = array("H")
    with (folder / "corpus.bin").open("rb") as file:
        seq.fromfile(file, (folder / "corpus.bin").stat().st_size // 2)
    boundary = {vocab.index(v) for v in ("", ".", ";", ":", "!", "?", ",")}
    aux = {vocab.index(v) for v in ("был", "была", "было", "были")}
    blocked = {vocab.index(v) for v in ("будет", "будут", "была", "был", "были", "было", "быть")}
    year = vocab.index("<year>")
    temporal = {vocab.index(v) for v in _GEN + ["год", "года", "году", "годах", "годы"]}
    loc_month = {
        i for i, w in enumerate(vocab) if w.endswith("е") and
        (w[:-1] + "ь" in _MONTH or w[:-1] in _MONTH)
    }
    counts = [Counter() for _ in range(4)]
    for i, token in enumerate(seq):
        if token not in forms or i <= 12 or i >= len(seq) - 12:
            continue
        has = int(seq[i - 1] in aux)
        if not has and any(t in blocked for t in seq[i - 3 : i]):
            continue
        lemma = forms[token]
        counts[has][lemma] += 1
        for direction in (-1, 1):
            for d in range(1, 11):
                k = i + d * direction
                if seq[k] in boundary:
                    break
                if seq[k] == year and (
                    seq[k + 1] in temporal or seq[k - 1] in temporal or seq[k - 1] in loc_month
                ):
                    counts[2 + has][lemma] += 1
                    break
            else:
                continue
            if seq[k] == year:
                break
    table = {lemma: [c[lemma] for c in counts] for lemma in set(forms.values())}
    print(len(forms), "forms,", len(table), "lemmas,",
          sum(min(v[2:]) >= 3 for v in table.values()), "both dated orders",
          [sum(c.values()) for c in counts])
    with gzip.open(folder / "timing.json.gz", "wt", encoding="utf-8") as file:
        json.dump(table, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    timing(**vars(cli.parse_args()))
