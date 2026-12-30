"""Populate the primary F graph of the fixed English translation choices."""
import argparse
import json
from pathlib import Path
import time

from .data import cached, sources
from .reader import LIMIT, profile
from .solver import blocks, parsed
from .translations import Translations, configure


def models(root, paths, storage):
    return Translations(paths, {'t':cached(root, 'mt'), 'u':cached(root, 'back')}, storage)


def prepare(docs, api, limit, report):
    start, cpu = time.perf_counter(), time.process_time()
    groups = {key:blocks(rows, api.t) for key,rows in docs.items()}
    article = {key:sorted(set(y for row in choices for option in row for y in parsed(option.english)))
               for key,choices in groups.items()}
    english = sorted(set(y for data in article.values() for y in data))
    print(len(english), 'unique English phrases, including boundary variants', flush=True)
    records = {}
    seen, frontier = set(), set(english)
    for i in range(1, limit+1):
        phase = f'primary.{i}'
        api.ensure('u', frontier, phase)
        api.ensure('t', (api.u(y) for y in frontier), phase)
        seen.update(frontier)
        frontier = {api.t(api.u(y)) for y in frontier} - seen
        canonical = api.canonical(i)
        records[i] = dict(all=profile(canonical, english),
                          articles={key:profile(canonical, vals) for key,vals in article.items()})
        print(phase, records[i]['all'], flush=True)
        data = dict(depth=i, records=records, meta=api.metadata(), cpu_seconds=time.process_time()-cpu,
                    seconds=time.perf_counter()-start)
        report.write_text(json.dumps(data, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--depth', type=int, default=LIMIT)
    args = parser.parse_args()
    configure()
    docs = sources(args.corpus)
    api = models(args.root, args.models, args.storage)
    prepare(docs, api, args.depth, args.output)


if __name__ == '__main__':
    main()
