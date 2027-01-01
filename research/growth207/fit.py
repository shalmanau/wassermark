"""Estimate local support for grammar slots in the training part alone."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from .discover import pairs

# Groups are hypotheses about a grammatical alternation, not statements
# of synonymy. Only edges attested as a pair enter the profile.
GROUPS = {
    "contrast": ("но", "однако", "тем не менее"),
    "sequence": ("затем", "потом", "после этого", "далее"),
    "sequence_clause": ("затем", "потом", "а затем", "после чего"),
    "later": ("позже", "позднее", "впоследствии", "в дальнейшем"),
    "first": ("первоначально", "изначально", "сначала"),
    "again": ("вновь", "снова", "опять"),
    "earlier": ("ранее", "раньше", "прежде"),
    "including": ("в частности", "к примеру", "например"),
    "mainly": ("в основном", "главным образом", "по большей части", "преимущественно"),
    "more": ("кроме того", "помимо этого", "к тому же"),
    "now": ("сейчас", "в настоящее время", "ныне"),
    "since": ("того времени", "тех пор", "этого времени"),
    "adverb": ("впервые", "в первый раз", "первый раз"),
    "bound": ("больше", "более", "свыше", "более чем"),
    "limit": ("только", "лишь", "всего", "всего лишь"),
    "number": ("около", "примерно", "приблизительно"),
    "cause": ("потому что", "поскольку", "так как"),
    "during": ("в ходе", "во время", "в период", "в процессе", "в годы"),
    "elapsed": ("через", "спустя"),
    "joint": ("вместе", "совместно"),
    "among": ("среди", "в числе"),
    "alternative": ("или", "либо"),
    "relative": ("где", "в котором", "в которой", "в которых", "на котором", "на которой"),
    "located": ("находится", "расположено", "расположен", "расположена", "располагается"),
}

for n, (simple, support, past, copula) in enumerate(
    zip(
        ("участвовал", "участвовала", "участвовали"),
        ("принимал", "принимала", "принимали"),
        ("был", "была", "были"),
        ("являлся", "являлась", "являлись"),
        strict=True,
    )
):
    GROUPS["take" + str(n)] = (simple, support + " участие")
    GROUPS["copula" + str(n)] = (past, copula)

for n, aux in enumerate(("был", "была", "было", "были")):
    GROUPS["passive" + str(n)] = ("", aux)

MOBILE = {
    "acc": ("его", "её", "ее", "их"),
    "dat": ("ему", "ей", "им"),
    "adv": ("здесь", "там", "позднее", "затем", "впоследствии", "впервые", "вновь", "снова"),
    "prep": tuple(
        p + " " + w
        for p, forms in {
            "к": ("нему", "ней", "ним"),
            "от": ("него", "неё", "них"),
            "с": ("ним", "ней", "ними"),
            "о": ("нём", "ней", "них"),
            "у": ("него", "неё", "них"),
        }.items()
        for w in forms
    ),
}
OPTIONAL = ("в период", "о том", "он", "она", "они", "в", "это", "также")


def fit(folder):
    vocab = json.loads((folder / "vocab.json").read_text())
    ids = {w: i for i, w in enumerate(vocab)}
    data = np.fromfile(folder / "corpus.bin", dtype="<u2")
    raw = {frozenset((p["a"], p["b"])): p["common"] for p in pairs(folder)}
    directed = defaultdict(list)
    need = set(OPTIONAL)
    for group, variants in GROUPS.items():
        for orig in variants:
            for new in variants:
                if orig != new and (n := raw.get(frozenset((orig, new)), 0)) >= 3:
                    directed[orig].append((group, new, n))
                    need.update((orig, new))
    for variant in MOBILE.values():
        need.update(variant)
    need.discard("")
    slots = {}
    mobile = {
        w: raw.get(frozenset((w, "")), 0) for variant in MOBILE.values() for w in variant
    }
    opts = {w: raw.get(frozenset((w, "")), 0) for w in OPTIONAL}
    for phrase in sorted(need):
        terms = [ids[w] for w in phrase.split()]
        # Match the least frequent token first. The vocabulary is ranked
        # by frequency among lower-case Russian words.
        pos = max(range(len(terms)), key=terms.__getitem__)
        hit = np.flatnonzero(data == terms[pos]) - pos
        hit = hit[(hit > 0) & (hit + len(terms) < len(data))]
        for j, code in enumerate(terms):
            if j != pos:
                hit = hit[data[hit + j] == code]
        sides = []
        for offset in (-1, len(terms)):
            freq = np.bincount(data[hit + offset])
            sides.append({vocab[i]: int(freq[i]) for i in np.flatnonzero(freq) if i})
        slots[phrase] = sides
    result = dict(edges=directed, slots=slots, mobile=mobile, optional=opts)
    with gzip.open(folder / "model.json.gz", "wt", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(len(directed), sum(map(len, directed.values())), len(slots))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    fit(**vars(cli.parse_args()))
