"""Use literal words only around likely locations of phrase-level alternation."""

import json
import sys
from pathlib import Path
from statistics import mean, median

from wassermark.meaning_boundary import columns
from wassermark.meaning_select import capacity
from wassermark.meaning_text import _digest, _pieces

from .study import Trial, collect


class Junction(Trial):
    def __init__(self, p, lex, kind):
        super().__init__(p, lex, "length")
        self.pivots = frozenset(
            ("и", "или", "либо", "а", "но", "также", "однако", "так", "еще", "вместе")
        )
        self.kind = kind

    def symbol(self, x):
        if self.kind in ("letters", "mixed", "tags") and x and x.isascii():
            return x
        if self.kind in ("mixed", "tags") and (x.endswith("о") or x.endswith("ее")):
            return x
        if self.kind == "tags" and x.endswith(
            (
                "ый",
                "ий",
                "ой",
                "ые",
                "ая",
                "ое",
                "ого",
                "ые",
                "ом",
                "их",
                "ых",
                "ому",
                "ему",
                "ую",
                "ых",
                "ими",
                "ыми",
                "ей",
            )
        ):
            return "adj"
        return super().symbol(x)

    def _links(self, left, seq, right):
        out = 0
        for word in (*seq, right):
            if word in self.pivots or left in self.pivots:
                a, b = left, word
            else:
                a, b = self.symbol(left), self.symbol(word)
            out ^= _digest(self.key, b"edge:" + a.encode() + b"\0" + b.encode())
            left = word
        return out


def run(root, out):
    import random

    base = json.loads((out / "results.json").read_bytes())["base-old"]
    users = list(collect(root))
    results = {}
    for name in ("paired", "rich"):
        lex = frozenset(json.loads((out / (name + ".lex")).read_bytes()))
        for mode in ("bare", "letters", "mixed", "tags"):
            values = {}
            for d, bank in users:
                p = _pieces(d["text"])
                s = Junction(p, lex, mode)
                choices, _ = columns(s, bank, 44)
                cap = capacity(choices)
                ok = 0
                ix = [i for i, w in enumerate(p.tokens) if w.isalpha() and len(w) > 3]
                rng = random.Random(158004 + int(d["id"]))
                for j in rng.sample(ix, 12):
                    word = p.tokens[j]
                    new = p.tokens[rng.choice([z for z in ix if p.tokens[z] != word])]
                    prev = p.tokens[j - 1] if j and p.groups[j - 1] == p.groups[j] else ""
                    nxt = (
                        p.tokens[j + 1]
                        if j + 1 < len(p.tokens) and p.groups[j + 1] == p.groups[j]
                        else ""
                    )
                    ok += s._links(prev, [word], nxt) == s._links(prev, [new], nxt)
                values[d["id"]] = [round(cap, 3), ok]
            diffs = [v[0] - base[x][0] for x, v in values.items()]
            print(
                name,
                mode,
                len(lex),
                round(median(x[0] for x in values.values()), 2),
                round(median(diffs), 2),
                round(mean(diffs), 2),
                round(mean(x[1] for x in values.values()) / 12, 3),
                flush=True,
            )
            results[name + "-" + mode] = values
    (out / "results2.json").write_text(json.dumps(results))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
