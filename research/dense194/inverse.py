"""Diagnostic upper bound on one-sided syntactic support for permutations."""

from pathlib import Path
import sys
import json
from collections import Counter

from wassermark.meaning_flex import edits
from wassermark.meaning_native import safe_bank, prepare


def run(folder, inp, out):
    log = Counter()
    with out.open("w") as stream:
        for i, r in enumerate(map(json.loads, inp.read_text().splitlines())):
            doc, off, a, b, k, s, t, h = r
            for y in safe_bank(t, prepare(t, edits(t, folder), compose=False)):
                if t[: y.start] + y.text + t[y.end :] != s:
                    continue
                log[(k, y.kind)] += 1
                print(json.dumps([i, k, y.kind], ensure_ascii=False), file=stream)
                break
    print(sum(log.values()), log.most_common(24))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
