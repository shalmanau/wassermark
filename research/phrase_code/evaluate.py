"""Fixed-key feasibility and exact random-offset coverage for the P6 lattices."""
from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path
from statistics import mean, median
import time

import numpy as np

from wassermark.phrase_code import PhraseCode
from wassermark.wordcode import Option, words, lexical_text

SEEDS = (2027,2039,2053)


def make_code(seed, modulus, pairs):
    rng = np.random.default_rng([6,seed])
    return PhraseCode(rng.bytes(32), int(rng.integers(modulus)), modulus=modulus, pairs=pairs)


def run(data):
    src = data['lattice']
    txt = ' '.join(g[0]['text'] for g in src)
    n = len(words(txt))
    if sum(min(len(words(t['text'])) for t in s) for s in src)<8:
        raise ValueError('fewer than eight words possible')
    stats = []
    example = None
    for via in ('lex','mt','both'):
        kept = [[v for v in group if via=='both' or v['via'] in ('original',via)] for group in src]
        options = [[Option(v['text'],v['cost']) for v in g] for g in kept]
        capacity = prod(map(len,options))
        for modulus in (401,2003):
            for pairs in (False,True):
                for seed in SEEDS:
                    code = make_code(seed,modulus,pairs)
                    start = time.process_time()
                    table = code.table(options)
                    phrase = code.send(table,1)
                    cpu_ms = 1000*(time.process_time()-start)
                    value = dict(generator=via, pairs=pairs, seed=seed, modulus=modulus,
                                 distinct_upper=capacity, reached=table.count,
                                 coverage=table.count/modulus,
                                 encoded=phrase is not None, cpu_ms=cpu_ms)
                    if phrase:
                        typed = lexical_text(phrase.text).replace(' ','   ').upper()
                        if code.read(typed) != 1:
                            raise ValueError('cannot retype')
                        idx = phrase.indices
                        value.update(cost=phrase.price,
                                     changed=sum(j!=0 for j in idx),
                                     mean_cos=mean(g[j]['cos'] for g,j in zip(kept,idx,strict=True)),
                                     word_delta=len(words(typed))-n)
                    stats.append(value)
                    if via == 'both' and pairs and modulus == 401 and seed == SEEDS[0]:
                        example = None if not phrase else dict(indices=phrase.indices)
    return dict(name=data['name'], sha256=data['sha256'], words=n, language=data['language'],
                mt_cpu=data['cpu'], mt_wall=data['wall'], sizes=[len(g) for g in src],
                representative=example, stats=stats)


def compact(rows):
    result = []
    for via in ('lex','mt','both'):
        for pairs in (False, True):
            for modulus in (401,2003):
                items = [x for r in rows for x in r['stats']
                         if x['generator']==via and x['pairs']==pairs and x['modulus']==modulus]
                sent = [x for x in items if x['encoded']]
                result.append(dict(
                    mode=via, pairs=pairs, modulus=modulus, n=len(rows), trials=len(items),
                    encoded=len(sent), changed=sum(x['changed']>0 for x in sent),
                    avg_coverage=mean(x['coverage'] for x in items),
                    avg_changed=mean(x['changed'] for x in sent) if sent else None,
                    cos=mean(x['mean_cos'] for x in sent) if sent else None,
                    mean_word_delta=mean(x['word_delta'] for x in sent) if sent else None,
                    cpu_ms=median(x['cpu_ms'] for x in items)))
    return result


def main(cache,out):
    docs = [run(json.loads(p.read_text())) for p in sorted(cache.glob('*.json'))]
    summary = {}
    for split in ('live','hc'):
        sample = [d for d in docs if d['name'].startswith('hc-') == (split=='hc')]
        if sample:
            summary[split] = dict(median_cpu=median(d['mt_cpu'] for d in sample),
                                  results=compact(sample))
    out.write_text(json.dumps(dict(documents=docs,summary=summary),ensure_ascii=False,
                              indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))
