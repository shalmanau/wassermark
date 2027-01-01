"""Frozen S198 sources and boundaries. Never open the held-back sample."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.holdout198.attacks import position
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import words

WRITERS = ("new", "old")
CHANNELS = ("rut5", "opus")
LIMITS = {"local": 80, "full": 20}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def change(before, after):
    if before == after:
        return "copy"
    return "surface" if words(before) == words(after) else "words"


@dataclass(frozen=True)
class Packet:
    index: int
    did: str
    writer: str
    clean: str
    mode: str
    text: str

    def payload(self):
        return Random(154000 + int(self.did)).randbytes(4).hex()

    def spans(self, scope):
        blocks = list(sentences(self.text))
        assert blocks and all(self.text[a:a + len(s)] == s for a, s in blocks)
        if scope == "full":
            return list(enumerate(blocks))
        if scope != "local":
            raise ValueError(scope)
        p, j, _ = position(self.text, self.did)
        found = [(n, (a, s)) for n, (a, s) in enumerate(blocks)
                 if a <= p.starts[j] < p.ends[j] <= a + len(s)]
        assert len(found) == 1
        return found


def packets(study: Path):
    seen = set()
    for i in range(80):
        row = json.loads((study / f"{i:03d}-1000.metrics").read_bytes())
        did = row["id"]
        assert did.isdigit() and did not in seen
        assert (row["index"], row["n"]) == (i, 1000)
        seen.add(did)
        for writer in WRITERS:
            trial = row["trials"][f"{writer}-raw0"]
            clean = trial["clean"]
            t = ""
            if clean != "refused":
                t = (study / f"{did}-{writer}.txt").read_bytes().decode("utf-8")
                assert digest(t) == trial["sha"]
            yield Packet(i, did, writer, clean, trial.get("mode", ""), t)
