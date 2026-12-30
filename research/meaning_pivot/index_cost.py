"""One unprimed translation index per whole article. Only model weights are reused."""
import argparse
import json
from pathlib import Path
import time

from wassermark.encoders import Translator
from .data import sources
from .extended import restrict
from .prepare import models
from .reader import profile
from .solver import blocks, parsed, solve
from .translations import Translations, configure


def now():
    return time.perf_counter(), time.process_time()


def elapsed(before):
    return dict(seconds=round(time.perf_counter()-before[0],4),
                cpu_seconds=round(time.process_time()-before[1],4))


def measure(key, rows, networks, paths, reference, max_depth):
    api = Translations(paths)
    api.networks.update(networks)
    phrases = sorted(set(s for row in rows for s in row))
    start = now()
    data = {}
    seeds = []
    for depth in (0,4,8,12,13):
        if depth > max_depth:
            continue
        step_start = now()
        if depth == 0:
            api.ensure('t', phrases, 'index.start')
            groups = blocks(rows,api.t)
            seeds = sorted({s for row in groups for option in row for s in parsed(option.english)})
        else:
            api.complete(seeds, depth, f'index.{depth}')
        timing = elapsed(step_start)
        index = elapsed(start)
        selection = now()
        canonical = api.canonical(min(depth,12))
        if depth == 0:
            selected = solve(groups,canonical,'pivot',2027,8)
        elif depth == 13:
            selected = solve(restrict(groups,canonical),canonical,'skip',2027,8)
        else:
            selected = solve(groups,canonical,'skip',2027,8)
        duration = elapsed(selection)
        common = {ch:set(entries).intersection(reference.mapping[ch]) for ch,entries in api.mapping.items()}
        changed = {ch:sum(api.mapping[ch][s]!=reference.mapping[ch][s] for s in subset)
                   for ch,subset in common.items()}
        data[depth] = dict(step=timing, cumulative_including_prior_lookups=index, lookup=duration,
                           reachable=sum(m>=0 for m in selected['masks']),
                           sizes={ch:len(data) for ch,data in api.mapping.items()},
                           comparable={ch:len(data) for ch,data in common.items()}, changed=changed,
                           cycles=profile(canonical,seeds) if depth else None)
        print(key,depth,data[depth]['sizes'],timing,duration,changed,flush=True)
    return dict(id=key, stages=data, meta=api.metadata())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--max-depth',type=int,default=13)
    args = parser.parse_args()
    configure()
    docs = sources(args.corpus)
    reference = models(args.root,None,args.storage)
    networks, startup = {}, {}
    for side, model in [('t','ru-en'),('u','en-ru')]:
        start = now()
        networks[side] = Translator(args.models/model)
        startup[side] = elapsed(start)
    results = []
    for key,rows in docs.items():
        results.append(measure(key, rows, networks, args.models, reference, args.max_depth))
        args.output.write_text(json.dumps(dict(startup=startup, articles=results),indent=2)+'\n')


if __name__ == '__main__':
    main()
