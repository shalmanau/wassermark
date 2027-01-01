"""Learn two-sided order counts with the same predicate lemma in both samples.

The fast corpus reader only estimates frequency. The writer uses the actual
Russian dependency tree and checks it again after rendering the new order.
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from wassermark.meaning_syntax import _morphology

_PREPS = frozenset(
    "в во на при перед после через вблизи под за для без от по с со к до из у над о об из-за".split()
)
_WORD = re.compile(r"[а-яёА-ЯЁ-]+")
_CASES = {
    "accs": "Acc", "ablt": "Ins", "datv": "Dat", "gent": "Gen",
    "gen2": "Gen", "loct": "Loc", "loc2": "Loc", "nomn": "Nom",
}


def morph_codes(vocab):
    morph = _morphology()
    tags, lemmas, cases = [], [], []
    for word in vocab:
        kind, lemma, case = "#", "", ""
        w = word.lower()
        if w in ("<year>", "<num>"):
            kind = "d"
        elif w in _PREPS:
            kind, lemma = "p", {"во": "в", "со": "с", "об": "о"}.get(w, w)
        elif _WORD.fullmatch(word):
            t = morph.parse(w)[0]
            pos = t.tag.POS
            if word[0].isupper() and not word.isupper():
                kind, lemma, case = "n", t.normal_form, _CASES.get(t.tag.case, "")
            elif pos == "VERB" and t.is_known:
                kind, lemma = "v", t.normal_form
            elif pos == "PRTS" and t.is_known:
                kind, lemma = "s", t.normal_form
            elif pos == "ADVB" and t.is_known:
                kind, lemma = "a", w
            elif pos in ("NOUN", "NPRO") or word.isupper():
                kind, lemma, case = "n", t.normal_form, _CASES.get(t.tag.case, "")
            elif pos in ("ADJF", "NUMR", "PRTF"):
                kind = "m"
            elif pos in ("CONJ", "PREP", "PRCL"):
                kind = "#"
        tags.append(kind)
        lemmas.append(lemma.replace("ё", "е"))
        cases.append(case)
    return tags, lemmas, cases


def count_orders(folder):
    vocab = json.loads((folder / "vocab.json").read_text())
    tag, lemma, case = morph_codes(vocab)
    seq = array("H")
    with (folder / "corpus.bin").open("rb") as file:
        seq.fromfile(file, (folder / "corpus.bin").stat().st_size // 2)
    print("vocabulary", len(vocab), "tokens", len(seq), flush=True)
    total = 0
    count = defaultdict(Counter)
    for i, t in enumerate(seq):
        if tag[t] not in ("v", "s") or i < 10 or i + 10 >= len(seq):
            continue
        if lemma[t] == "быть" and tag[seq[i + 1]] == "s":
            continue
        v = lemma[t]
        if tag[t] == "s" and lemma[seq[i - 1]] == "быть":
            start = i - 1
        else:
            start = i
        total += 1
        for direction in (-1, 1):
            pivot = start if direction == -1 else i
            for distance in range(1, 7):
                a = pivot + direction * distance
                token = seq[a]
                seen = tag[token]
                if seen in "dnm":
                    continue
                if seen not in ("p", "a"):
                    break
                operator = seen + "/" + lemma[token]
                b = a + 1
                if seen == "p":
                    while tag[seq[b]] in "md" and b - a <= 3:
                        b += 1
                    if tag[seq[b]] != "n":
                        break
                    b += 1
                if direction == -1 and b > start:
                    break
                gap = start - b if direction == -1 else a - i - 1
                if gap < 0 or gap > 3:
                    break
                state = ("L" if direction == -1 else "R") + ("1" if gap else "0")
                count[(v, operator)][state] += 1
                if seen == "p" and case[seq[b - 1]]:
                    count[(v, operator + "/" + case[seq[b - 1]])][state] += 1
                break
    output = {}
    for (v, op), tally in count.items():
        if sum(tally.values()) < 2:
            continue
        output[v + "|" + op] = [tally[k] for k in ("L0", "L1", "R0", "R1")]
    print("verbs", total, "pairs", len(count), "kept", len(output), flush=True)
    with gzip.open(folder / "orders.json.gz", "wt", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    count_orders(**vars(cli.parse_args()))
