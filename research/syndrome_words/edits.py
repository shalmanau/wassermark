"""Retyping, word edits inside and outside the guarantee, and R1h replacements."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from research.word_payload.extended import more
from research.word_payload.pilot import CASES, SEEDS, source
from research.rewriting.editorial import rewritten, render
from .pilot import reader, WIDTHS


def verdict(codec, text, bits, value):
    z = codec.decode(text)
    return "silent" if not z.detected else "right" if (z.bits,z.value)==(bits,value) else "wrong"


def run(out):
    src = source()
    parts = [p for s in src for p in s]
    reports = {}
    replacements = rewritten()
    for mode, alpha in WIDTHS:
        stats = reports[f"{mode}-{alpha}"] = {}
        for seed in SEEDS:
            key = np.random.default_rng([72819,seed]).bytes(39)
            codec = reader("s8", mode, alpha, key)
            prep = codec.prepare(parts)
            for bits, v in CASES:
                ans = prep.encode(v, bits=bits)
                assert ans is not None
                for kind, modified in more(ans.text, seed):
                    outcome = verdict(codec, modified, bits, v)
                    stats.setdefault(kind, Counter())[outcome] += 1
                    if kind not in ("3","4") and (kind != "two" or mode == "two"):
                        assert outcome == "right"
                sentences = render(src, ans)
                for i, t in enumerate(replacements):
                    changed = sentences.copy()
                    changed[i] = t
                    stats.setdefault("R1h", Counter())[verdict(codec," ".join(changed),bits,v)] += 1
        print(mode, alpha, {k:dict(v) for k,v in stats.items()}, flush=True)
    out.write_text(json.dumps(reports, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
