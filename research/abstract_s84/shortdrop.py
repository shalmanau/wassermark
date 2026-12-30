"""Reproduce the S86 short-omission pilot, using the same inputs as S84-B4."""
import sys
import json
from pathlib import Path
import random

from .trial import attacks, Cache, dump, HERE
from .dense_trial import replace
from wassermark import abstract_blind as blind
from wassermark import abstract_drop as drop
from wassermark.abstract_code import split


def prepare(work,cache):
    docs = {x['id']:x['sentences'] for x in json.loads((work/'corpus.json').read_text())}
    rows, review = [], []
    for r in json.loads((work/'write.json').read_text()):
        if r['method']!='blind':
            continue
        source = split(' '.join(docs[r['id']]))
        value = r['value'] % 16
        ids = drop.encode(source,cache(source),value,r['seed'])
        text = ' '.join(source[i] for i in ids)
        rows.append(dict(id=r['id'],seed=r['seed'],value=value,ids=ids,lang=r['lang'],
                         n=len(source),words=len(text.split()),total=len(' '.join(source).split())))
        if r['seed']==2027:
            review.append(dict(id=r['id'],source=source,summary=text))
    random.Random(8601).shuffle(review)
    dump(work/'drop_review.json',[dict(no=i,source=r['source'],summary=r['summary'])
                                  for i,r in enumerate(review)])
    dump(work/'drop_mapping.json',[dict(no=i,id=r['id'],method='drop') for i,r in enumerate(review)])
    print('review ready',flush=True)
    return rows,docs


def main(work,encoder):
    cache = Cache(encoder)
    rows,docs = prepare(work,cache)
    mt = {lang:json.loads((work/f'{lang}-mt.json').read_text()) for lang in ('ru','en')}
    for r in rows:
        chosen = [docs[r['id']][i] for i in r['ids']]
        cond = dict(attacks(chosen,{'mt':mt[r['lang']]}))
        cond['replace'] = replace(chosen,r['lang'])
        r['read'] = {name:blind.decode(cache(parts),4,r['seed']) if len(parts)>=2 else None
                     for name,parts in cond.items()}
    dump(HERE/'drop_results.json',rows)
    for lang in ('ru','en','all'):
        subset = [r for r in rows if lang in ('all',r['lang'])]
        print(lang,len(subset),sum(len(r['ids'])/r['n'] for r in subset)/len(subset),
              sum(r['words']/r['total'] for r in subset)/len(subset),
              {a:sum(t['read'][a]==t['value']==t['read']['clean'] for t in subset)
                    for a in rows[0]['read']})


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))


def verify_failures(work,encoder):
    from itertools import combinations
    cache = Cache(encoder)
    rows = json.loads((HERE/'drop_results.json').read_text())
    docs = {x['id']:x['sentences'] for x in json.loads((work/'corpus.json').read_text())}
    counts = []
    for r in rows:
        if r['read']['clean'] == r['value']:
            continue
        x = cache(split(' '.join(docs[r['id']])))
        counts_by_symbol = [0]*16
        for d in (1,2,3):
            for removed in combinations(range(1,len(x)),d):
                kept = [i for i in range(len(x)) if i not in removed]
                answer = blind.decode(x[kept],4,r['seed'])
                counts_by_symbol[answer] += 1
        counts.append(dict(id=r['id'],seed=r['seed'],value=r['value'],counts=counts_by_symbol))
        print(r['id'],r['seed'],counts_by_symbol[r['value']],flush=True)
    dump(HERE/'drop_feasible.json',counts)
