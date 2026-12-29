"""Standalone offline replay. Run with ufal.udpipe 1.4.0.1 and the pinned model."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import resource
from time import process_time

from .study import HERE, schedules, identifiers
from .syntax import Syntax, write, VariantError


def verify(parser, row, expanded):
    text = row['text']
    parser.expanded = expanded
    parser.calls = 0
    t = process_time()
    slots = parser.collect(text)
    latency, calls = process_time()-t, parser.calls
    # Memoize repeated public *fields* in this verification only. The first
    # parse above and the research API never use this cache.
    parser.local = lru_cache(maxsize=2048)(parser.local)
    parser.parse = lru_cache(maxsize=4096)(parser.parse)
    probes = schedules(slots, 51022+row['id'])
    refused = wrong = 0
    example = None
    for ds in sorted(probes):
        rendered = write(text, slots, ds)
        recovered = parser.collect(rendered)
        if [(s.variants, s.current) for s in recovered] != [
                (s.variants, i) for s, i in zip(slots,ds,strict=True)]:
            refused += 1
            if example is None:
                example = rendered
            continue
        if (write(rendered, recovered, [s.current for s in slots]) != text or
                identifiers(text) != identifiers(rendered)):
            wrong += 1
    del parser.parse, parser.local
    radices = [len(s.variants) for s in slots]
    return dict(id=row['id'], expanded=expanded, bits=math.prod(radices).bit_length()-1,
                radices=radices, probes=len(probes), refused=refused, errors=wrong,
                initial_calls=calls, initial_cpu=round(latency,4), first_failure=example)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('model', type=Path)
    arg.add_argument('--out', type=Path, default=HERE/'syntax_result.json')
    args = arg.parse_args()
    t = process_time()
    parser = Syntax(args.model)
    init = process_time()-t
    source = json.loads((HERE/'withheld.json').read_text()) + json.loads((HERE/'development.json').read_text())
    rows = []
    for expanded in (False, True):
        for row in source:
            record = verify(parser,row,expanded)
            print(record,flush=True)
            rows.append(record)
    result = dict(init_cpu=round(init,4), total_cpu=round(process_time()-t,4),
                  max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, runs=rows)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
