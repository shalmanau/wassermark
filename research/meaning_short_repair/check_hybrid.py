"""Reproduce the supplemental hybrid readings on the stored edit indices."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

from .hybrid import MODES, choose, decode
from .sources import KEYS, sources
from .verify import attacks
from wassermark import meaning_text as old

HOME = Path(__file__).parent


def main(root):
    stats = defaultdict(Counter)
    for n in range(1, 257):
        for mode in MODES:
            rule = choose(n, mode)
            if rule:
                base = Fraction(1+old.MASK*n, 1 << old.check_width(n, True))
                assert base+rule.measure() <= Fraction(1, 2048)
    rows = json.loads((HOME/"hybrid.json").read_text())
    indexed = {(r["family"], r["doc"]): r for r in rows}
    families = {r["family"] for r in rows}
    for doc in sources(root, families):
        row = indexed[doc.family, doc.label]
        for x in row["added"]:
            text = old.apply(doc.text, [doc.edits[i] for i in x["edits"]])
            assert sha256(text.encode()).hexdigest() == x["digest"]
            key, mode = KEYS[x["key"]], x["mode"]
            assert decode(text, key, mode).message == x["message"]
            stats[mode]["successes"] += 1
            for kind, damaged in attacks(text):
                read = decode(damaged, key, mode)
                assert read.records[0].protected and read.records[0].message == x["message"]
                stats[mode][kind] += 1
                stats[mode]["ambiguous"] += int(read.status == "ambiguous")
        if row["added"]:
            print(row["family"], row["doc"], flush=True)
    (HOME/"hybrid_check.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
