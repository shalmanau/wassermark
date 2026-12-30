"""Re-render indexed writes, then edit actual word spans in each group."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from .bench import FAMILIES, MESSAGES
from .sources import KEYS, VOCAB, sources
from wassermark import meaning_text as old
from wassermark import meaning_short_repair as new


def attacks(text):
    p = old._pieces(text)
    for i in range(p.n):
        a = bisect_left(p.groups, i)
        b = bisect_left(p.groups, i+1, a)
        other = "изменение" if len(p.tokens[a]) < 4 else "он"
        yield "word", text[:p.starts[a]] + other + text[p.ends[a]:]
        yield "group", text[:p.starts[a]] + "Произвольное новое предложение" + text[p.ends[b-1]:]


def verify(packet, message, decoder, stats, timing):
    assert decoder(packet) == old.Decoded(message, True)
    stats["packets"] += 1
    for kind, damaged in attacks(packet):
        start = process_time()
        decoded = decoder(damaged)
        timing.append((process_time()-start)*1000)
        if not decoded or decoded.message != message or not decoded.protected:
            raise AssertionError((message, decoded, kind))
        stats[kind] += 1
        stats[kind+"_corrected"] += int(decoded.corrected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--schemes", nargs="+", default=("q6", "mix", "reserve", "long4"))
    args = parser.parse_args()
    table = defaultdict(list)
    for name in args.families:
        if name in ("bank3_long", "bank3_dev"):
            name = "bank3"
        with (args.input/(name+".csv")).open() as stream:
            for r in csv.DictReader(stream):
                if r["scheme"] in args.schemes:
                    table[name, r["doc"]].append(r)
    results, elapsed = defaultdict(lambda: defaultdict(Counter)), defaultdict(list)
    for doc in sources(args.root, args.families):
        for r in table[doc.family, doc.label]:
            key, scheme = KEYS[int(r["key"])], r["scheme"]
            for message in MESSAGES:
                if int(r[message+"_success"]):
                    chosen = [doc.edits[int(i)] for i in r[message+"_selected"].split()]
                    output = old.apply(doc.text, chosen)
                    assert sha256(output.encode()).hexdigest() == r[message+"_sha256"]
                    def decoder(text):
                        if scheme == "q6":
                            return old.decode(text, key=key)
                        return new.decode(text, key=key, scheme=scheme, vocabulary=VOCAB)
                    verify(output, message, decoder, results[doc.family][scheme], elapsed[scheme])
        print(doc.family, doc.label, flush=True)
    timing = {k: dict(n=len(v), median=round(median(v), 4), p95=round(sorted(v)[int(len(v)*.95)], 4))
              for k, v in elapsed.items()}
    args.output.write_text(json.dumps(dict(results=results, ms=timing), indent=2)+"\n")
    print(timing)


if __name__ == "__main__":
    main()
