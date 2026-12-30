"""Read the extended S97 selections under an alternative RU→EN decoder."""
import argparse
import json
from pathlib import Path
import time

from .data import PROJECT, cached, sources
from .extended import DEPTHS
from .external import attack, evaluate_group
from .prepare import models
from .solver import surface
from .translations import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--known', type=Path, default=PROJECT/'extended.json')
    args = parser.parse_args()
    configure()
    start, cpu = time.perf_counter(), time.process_time()
    docs = sources(args.corpus)
    api = models(args.root, args.models, args.storage)
    known = json.loads(args.known.read_text())
    table = cached(args.root, 'beam')
    results = []
    for key, rows in docs.items():
        subset = [r for r in known['records'] if r['id']==key]
        codes = sorted({m for r in subset for m in r['masks'] if m>=0})
        texts = (attack(surface(rows,m), table) for m in codes)
        api.prime(texts, max(DEPTHS), f'extended.beam.{key}')
        for depth in DEPTHS:
            batch = [r for r in subset if r['depth']==depth]
            records = evaluate_group(key,rows,batch,table,api,depth,'beam')
            results.extend(dict(r,depth=depth) for r in records)
        payload = dict(records=results, meta=api.metadata(), channel='beam',
                       seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
        args.output.write_text(json.dumps(payload, separators=(',',':'))+'\n')
        print('finished', key, round(time.perf_counter()-start,2), round(time.process_time()-cpu,2),flush=True)


if __name__ == '__main__':
    main()
