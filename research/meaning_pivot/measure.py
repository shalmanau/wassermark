"""One-view assignment and repeated blind reads of all observed strings."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

from research.meaning_joint.codec import SEEDS
from wassermark.abstract_code import split
from .data import PROJECT, sources
from .prepare import models
from .reader import LIMIT, MODES, final_reader, language
from .solver import blocks, solve, surface
from .translations import configure

VIEWS = ('clean', 'mt', 'back', 'aligned')
JOINT = PROJECT.parent/'meaning_joint'


def old_records():
    """Only for the separate paired baseline, never used in assignment."""
    records = []
    for bits, name in [(4,'editor_run.json'),(8,'byte.json')]:
        for article in json.loads((JOINT/name).read_text())['articles']:
            rows = article['pools']['full']['records'] if bits == 4 else article['records']
            for row in rows:
                if row['method'] != 'pair' or (bits == 4 and row['check'] != 7):
                    continue
                records.append(dict(id=article['id'], mode='s89', seed=row['seed'], bits=bits,
                                    masks=row['masks'], edits=row.get('edits',row.get('stats',{}).get('edits',0))))
    return records


def assign(docs, api, canonical):
    output = []
    reference = json.loads((PROJECT/'plain.json').read_text())['records']
    expected = {(r['id'],r['seed'],r['bits']):r['masks'] for r in reference}
    for key, rows in docs.items():
        groups = blocks(rows, api.t)
        for bits in (4,8):
            for seed in SEEDS:
                for mode in MODES:
                    record = solve(groups, canonical, mode, seed, bits)
                    if mode == 'pivot':
                        assert record['masks'] == expected[(key,seed,bits)]
                    output.append(dict(id=key, blocks=len(groups), **record))
        print('assigned', key, flush=True)
    return output


def choose_samples(docs, records):
    result = {}
    for key, rows in docs.items():
        candidates = [r for r in records if r['id']==key and r['bits']==4 and r['seed']==SEEDS[0]]
        for mode in ('strict','last','pivot'):
            record = next(r for r in candidates if r['mode'] == mode)
            match = next(((v,m) for v,m in enumerate(record['masks']) if m>=0), None)
            if match is not None:
                v,m = match
                text = surface(rows,m)
                result[key] = dict(mode=mode, seed=SEEDS[0], bits=4, value=v, code=m,
                                   sha256=hashlib.sha256(text.encode()).hexdigest())
                break
    return result


def present(rows, mask, api):
    """External channel definitions. 'back' re-splits the actual English article."""
    text = surface(rows, mask)
    direct = [api.t(s) for s in split(text)]
    english = ' '.join(direct)
    return dict(clean=text, mt=english,
                back=' '.join(api.u(y) for y in split(english)),
                aligned=' '.join(api.u(y) for y in direct))


def conditions(texts, canonical):
    ys = split(texts['mt'])
    us = [canonical.reverse(y) for y in ys]
    fs = [canonical.translate(u) for u in us]
    stable = split(' '.join(us)) == us and split(' '.join(fs)) == fs
    open_paths = sum(canonical.cycle(y).period is None for y in ys)
    return bool(stable), open_paths, len(ys)


def prepare_return(docs, records, api, depth):
    for key, rows in docs.items():
        codes = sorted({m for r in records if r['id'] == key for m in r['masks'] if m >= 0})
        texts = set()
        for code in codes:
            actual = present(rows, code, api)
            texts.update((actual['back'],actual['aligned']))
        api.prime(texts, depth, f'return.{key}')


def mark(view, reader):
    if view is None:
        return '!!'
    answer = reader(view)
    return '..' if answer is None else f'{answer:02x}'


def score(rows, records, api, canonical):
    @lru_cache(maxsize=4096)
    def cases(mask):
        strings = present(rows, mask, api)
        stable, missing, total = conditions(strings, canonical)
        return strings, stable, missing, total

    @lru_cache(maxsize=16384)
    def mapped(text, mode):
        return canonical.form(text, mode) if mode != 's89' else text

    for r in records:
        reader = lru_cache(maxsize=2048)(final_reader(r['seed'], r['bits']))
        counts = Counter()
        traces = {ch:[] for ch in VIEWS}
        for target, code in enumerate(r['masks']):
            if code < 0:
                counts['sender_refusal'] += 1
                for status in traces.values():
                    status.append('--')
                continue
            counts['sent'] += 1
            texts, stable, missing, total = cases(code)
            forms = {ch:mapped(text, r['mode']) for ch,text in texts.items()}
            hits = set()
            for ch, form in forms.items():
                answer = mark(form, reader)
                traces[ch].append(answer)
                if answer == f'{target:02x}':
                    hits.add(ch)
                counts[ch] += int(ch in hits)
            pair = 'clean' in hits and 'mt' in hits
            counts['pair'] += int(pair)
            counts['triple'] += int(pair and 'back' in hits)
            counts['identical_pair'] += int(forms['clean'] is not None and forms['clean']==forms['mt'])
            counts['identical_triple'] += int(forms['clean'] is not None and
                                             forms['clean']==forms['mt']==forms['back'])
            counts['fully_cyclic'] += int(missing == 0)
            counts['phrase_occurrences'] += total
            counts['open_paths'] += missing
            counts['stable_boundaries'] += int(stable)
            counts['aligned_equals_back'] += int(texts['aligned']==texts['back'])
            if r['mode'] in ('strict','last') and not missing and stable:
                valid = (language(texts['back'])=='ru' and forms['back'] is not None and
                         forms['clean'] is not None and forms['clean']==forms['mt'])
                counts['guarantee'] += int(valid)
                if valid:
                    assert forms['clean'] == forms['back']
        r.update(stats=counts, trace={ch:''.join(data) for ch,data in traces.items()})
    cases.cache_clear()
    mapped.cache_clear()


def nulls(docs, api, canonical):
    rows = []
    for key, variants in docs.items():
        texts = present(variants, 0, api)
        for mode in MODES:
            for bits in (4,8):
                forms = [canonical.form(texts[ch], mode) for ch in ('clean','mt')]
                outcomes = [[mark(f,final_reader(seed,bits)) for f in forms] for seed in SEEDS]
                rows.append(dict(id=key, mode=mode, bits=bits, answers=outcomes))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--depth', type=int, default=LIMIT)
    args = parser.parse_args()
    configure()
    start, cpu = time.perf_counter(), time.process_time()
    docs = sources(args.corpus)
    api = models(args.root, args.models, args.storage)
    canonical = api.canonical(args.depth)
    records = assign(docs, api, canonical)
    samples = choose_samples(docs, records)
    folder = args.storage.parent
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'samples.json').write_text(json.dumps({key:surface(docs[key],s['code'])
                                                  for key,s in samples.items()}, ensure_ascii=False))
    (folder/'assigned.json').write_text(json.dumps(records))
    prepare_return(docs, records, api, args.depth)
    records.extend(old_records())
    for key, rows in docs.items():
        score(rows, [r for r in records if r['id'] == key], api, canonical)
        print('read', key, round(time.perf_counter()-start,2), round(time.process_time()-cpu,2), flush=True)
    data = dict(records=records, samples=samples, controls=nulls(docs,api,canonical),
                meta=api.metadata(), depth=args.depth, seconds=time.perf_counter()-start,
                cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(data, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
