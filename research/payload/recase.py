"""Fixed, predeclared recovery of an internal view from canonical letters only.

The displayed string is never changed. No language ID enters the encoder.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import unicodedata

from wassermark.live_mark import canonical_item

GSD_URL = ("https://raw.githubusercontent.com/UniversalDependencies/UD_German-GSD/"
           "f223fbc336bcbf445ccc3a9c05d5833023cb6148/de_gsd-ud-train.conllu")
GSD_SHA = "6cb1b600029292fb7bf60531a1d6d7824544791d732c0f7abae8102a2ac337bf"
GERMAN = frozenset(("der die das den dem des ein eine einer einen einem eines und oder aber am im "
                    "zum zur bei von für mit auf aus über ist sind zu sich vor neben unter nicht").split())
ENGLISH = frozenset("a an the and or but is are to of on from for with at by not as this that his her he she they it".split())
VIEWS = ("C", "F", "P", "N", "FP", "FN", "PN", "FPN")


def load_nouns(folder: Path):
    path = folder / "de_gsd-ud-train.conllu"
    if not path.exists():
        import requests

        r = requests.get(GSD_URL, timeout=(15, 120))
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != GSD_SHA:
            raise ValueError("unexpected German treebank")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != GSD_SHA:
        raise ValueError("German UD train checksum changed")
    total, nouns, phrases = Counter(), Counter(), set()
    for line in path.read_text().splitlines():
        if line.startswith("# text = "):
            label = letters(line[len("# text = "):])
            if label:
                phrases.add(label)
            continue
        row = line.split("\t")
        if not row[0].isdigit() or not row[1].isalpha():
            continue
        token = row[1].casefold()
        total[token] += 1
        if row[3] == "NOUN":
            nouns[token] += 1
    vocab = {s for s, n in nouns.items() if n >= 2 and n * 5 >= 4 * total[s]}
    return frozenset(vocab), phrases


def letters(text):
    """Independent split by alphabetic Unicode characters, to check canonical_item."""
    normalized = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return " ".join("".join(c if c.isalpha() else " " for c in normalized).split())


def likely_german(tokens):
    return sum(t in GERMAN for t in tokens) > sum(t in ENGLISH for t in tokens)


def uppercase(t):
    candidate = t[0].upper() + t[1:]
    return candidate if letters(candidate) == t else t


def restored(text, view, vocab):
    if view == "raw":
        return text
    if view not in VIEWS:
        raise ValueError("unexpected recasing method")
    s = canonical_item(text)
    tokens = s.split()
    if "N" in view and likely_german(tokens):
        for i in range(1, len(tokens)):
            if tokens[i] in vocab:
                tokens[i] = uppercase(tokens[i])
    if "F" in view:
        tokens[0] = uppercase(tokens[0])
    result = " ".join(tokens) + ("." if "P" in view else "")
    if canonical_item(result) != s:
        raise ArithmeticError("the restored string changed its canonical letters")
    return result
