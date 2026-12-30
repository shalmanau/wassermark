"""Initial measurement on the English pivot without running new translations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from research.meaning_joint.codec import SEEDS
from wassermark.abstract_code import split
from .data import cached, digest, sources
from .reader import Canonical, PivotReader
from .solver import blocks, solve, surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'root', 'report'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    mt = cached(args.root, 'mt')
    canonical = Canonical(mt.__getitem__, None)
    results = []
    for key, rows in sources(args.corpus).items():
        groups = blocks(rows, mt.__getitem__)
        for bits in (4,8):
            for seed in SEEDS:
                stats = Counter()
                reader = PivotReader(canonical, 'pivot', seed, bits)
                result = solve(groups, canonical, 'pivot', seed, bits)
                for target, code in enumerate(result['masks']):
                    if code < 0:
                        stats['sender_refusal'] += 1
                        continue
                    text = surface(rows, code)
                    mt_text = ' '.join(mt[s] for s in split(text))
                    a,b = reader(text),reader(mt_text)
                    stats['sent'] += 1
                    stats['clean'] += int(a == target)
                    stats['mt'] += int(b == target)
                    stats['pair'] += int(a == b == target)
                results.append(dict(id=key, blocks=len(groups), counts=stats, **result))
                print(key,bits,seed,dict(stats),result['edits'],round(time.process_time()-cpu,2),flush=True)
    data = dict(records=results, mt_hash=digest(mt), cpu_seconds=time.process_time()-cpu,
                seconds=time.perf_counter()-start)
    args.report.write_text(json.dumps(data, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
