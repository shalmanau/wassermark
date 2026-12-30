"""S97-L: strict, last, skip and prechecked skip over a fixed graph."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

from research.meaning_joint.codec import SEEDS
from wassermark.abstract_code import split
from .data import sources
from .measure import mark, present
from .prepare import models, prepare
from .reader import final_reader, language, profile
from .solver import blocks, parsed, solve
from .translations import configure

DEPTHS = (4,8,12)


def representation(orbit):
    return orbit.form if orbit.period else ''


def consistent(y, canonical):
    return representation(canonical.cycle(y)) == representation(canonical.cycle(canonical.transition(y)))


def restrict(groups, canonical):
    return [[option for option in group if all(consistent(y,canonical) for y in parsed(option.english))]
            for group in groups]


def assign(key, rows, canonical):
    groups = blocks(rows,canonical.translate)
    restricted = restrict(groups,canonical)
    for mode in ('strict','last','skip','safe'):
        current = restricted if mode=='safe' else groups
        for bits in (4,8):
            for seed in SEEDS:
                reader_mode = 'skip' if mode=='safe' else mode
                r = solve(current,canonical,reader_mode,seed,bits)
                r.update(id=key, mode=mode, depth=canonical.limit, reader_mode=reader_mode,
                         unsafe=sum(map(len,groups))-sum(map(len,current)))
                yield r


def evaluate(rows, api, depth, records, parse=split):
    canonical = api.canonical(depth,parse=parse)

    @lru_cache(maxsize=8192)
    def cases(mask):
        strings = present(rows, mask, api)
        return tuple(strings[k] for k in ('clean','mt','back'))

    codes = {m for r in records for m in r['masks'] if m>=0}
    api.prime((cases(m)[2] for m in codes), depth, 'extended.return', parse=parse)

    @lru_cache(maxsize=12288)
    def bases(text):
        return canonical.english(text)

    @lru_cache(maxsize=12288)
    def mapped(english, mode):
        return canonical.mapped(english, mode)

    @lru_cache(maxsize=8192)
    def condition(english, back):
        ys = split(english)
        us = [canonical.reverse(y) for y in ys]
        fs = [canonical.translate(u) for u in us]
        stable = split(back)==us and parse(' '.join(fs))==fs and parse(english)==ys
        all_cycles = all(canonical.cycle(y).period is not None for y in ys)
        all_consistent = all(consistent(y,canonical) for y in ys)
        return stable, all_cycles, all_consistent

    for r in records:
        reader = lru_cache(maxsize=2048)(final_reader(r['seed'], r['bits']))
        stats, codes = Counter(), []
        trace = {ch:[] for ch in ('clean','mt','back')}
        for target, code in enumerate(r['masks']):
            expected = f'{target:02x}'
            if code >= 0:
                x,y,z = cases(code)
                forms = [mapped(bases(text),r['reader_mode']) for text in (x,y,z)]
                answers = [mark(form, reader) for form in forms]
                identical = bool(forms[0]) and forms[0]==forms[1]==forms[2]
                if r['mode']=='safe' and (not identical or answers[0]!=expected):
                    stats['postfilter_refusal'] += 1
                    code = -1
            if code < 0:
                stats['sender_refusal'] += 1
                codes.append(-1)
                for s in trace.values():
                    s.append('--')
                continue
            codes.append(code)
            stats['sent'] += 1
            stats['edits_sent'] += sum(bool((code>>(2*i)) & 3) for i in range(15))
            for ch,answer in zip(trace,answers,strict=True):
                trace[ch].append(answer)
                stats[ch] += int(answer==expected)
            stats['pair'] += int(answers[0]==answers[1]==expected)
            stats['triple'] += int(answers[0]==answers[1]==answers[2]==expected)
            stats['identical'] += int(identical)
            stable, all_cycles, all_consistent = condition(y,z)
            stats['stable'] += int(stable)
            stats['all_cycles'] += int(all_cycles)
            sufficient = all_consistent if r['reader_mode']=='skip' else all_cycles
            certified = (stable and sufficient and language(z)=='ru' and
                         bool(forms[0]) and forms[0]==forms[1] and forms[2] is not None)
            stats['guarantee'] += int(certified)
            if certified:
                assert identical
        r.update(stats=stats, trace={ch:''.join(s) for ch,s in trace.items()}, masks=codes)
    cases.cache_clear()
    condition.cache_clear()
    mapped.cache_clear()
    bases.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    configure()
    start, cpu = time.perf_counter(), time.process_time()
    docs = sources(args.corpus)
    api = models(args.root, args.models, args.storage)
    prepare(docs, api, max(DEPTHS)+1, args.output.with_name('long_closure.json'))
    results = []
    for key,rows in docs.items():
        by_depth = {}
        for depth in DEPTHS:
            by_depth[depth] = list(assign(key,rows,api.canonical(depth)))
        for depth in reversed(DEPTHS):
            batch = by_depth[depth]
            evaluate(rows,api,depth,batch)
            results.extend(batch)
            print('extended',key,depth,round(time.process_time()-cpu,2),flush=True)
            data = dict(records=results, meta=api.metadata(), cpu_seconds=time.process_time()-cpu,
                        seconds=time.perf_counter()-start)
            args.output.write_text(json.dumps(data, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
