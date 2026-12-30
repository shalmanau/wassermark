"""Recompute the S84 paired trial from the independent corpus and cached rewrites."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from time import perf_counter
import numpy as np

from wassermark import abstract_blind as blind
from wassermark.abstract_code import book, read, split
from wassermark.minilm import MiniLM

HERE = Path(__file__).parent
SEEDS = (2027,2039,2053)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1)+'\n')


class Cache:
    def __init__(self, path):
        self.model = MiniLM(path)
        self.cache = {}

    def __call__(self, items):
        for x in items:
            if x not in self.cache:
                self.cache[x] = self.model.encode(x)
        return np.stack([self.cache[x] for x in items])


def write(work, encode):
    docs = json.loads((work/'corpus.json').read_text())
    rows, review, retell = [], [], []
    rng = {s: random.Random(s) for s in SEEDS}
    for doc in docs:
        source = split(' '.join(doc['sentences']))
        assert source == [' '.join(x.split()) for x in doc['sentences']]
        vectors = encode(source)
        n = len(source)
        k = book(n).k
        for seed in SEEDS:
            value = rng[seed].randrange(256)
            for method in ('sum','plain','first','blind'):
                start = perf_counter()
                if method=='blind':
                    ids = blind.encode(vectors,value,8,k,seed)
                else:
                    ids = book(n,method!='plain').select(vectors,value,8,method!='first')
                text = ' '.join(source[i] for i in ids)
                rows.append(dict(id=doc['id'],lang=doc['lang'],seed=seed,value=value,method=method,
                                 n=n,ids=list(map(int,ids)),words=len(text.split()),
                                 words_source=sum(len(x.split()) for x in source),
                                 select_ms=round((perf_counter()-start)*1000,3)))
                if seed == SEEDS[0] and method=='sum':
                    review.extend([dict(id=doc['id'],source=source,summary=t,method=m)
                                   for t,m in [(text,'sum'),(' '.join(source[:k]),'lead')]])
                    retell.append(dict(id=doc['id'],summary=text))
    random.Random(8401).shuffle(review)
    dump(work/'review.json',[dict(no=i,**{k:r[k] for k in ('source','summary')})
                            for i,r in enumerate(review)])
    dump(work/'mapping.json',[dict(no=i,id=r['id'],method=r['method']) for i,r in enumerate(review)])
    dump(work/'retell.json',retell)
    dump(work/'write.json',rows)
    return rows


def overlap(a,b):
    # Cosine of token counts, identical alignment and acceptance rule.
    def unit(t):
        c = Counter(re.findall(r'\w+',t.casefold()))
        norm = sum(x*x for x in c.values())**.5 or 1
        return {word:x/norm for word,x in c.items()}
    keys = list(map(unit,b))
    return np.array([[sum(z*y.get(w,0) for w,z in x.items()) for y in keys] for x in map(unit,a)])


def attacks(items, transforms):
    mid = len(items)//2
    def drop(seq):
        return seq[:mid]+seq[mid+1:]
    def decode(seq):
        return split(' '.join(seq))
    yield 'clean',decode(items)
    words = list(re.finditer(r'\b[^\W\d_]+\b',' '.join(items)))
    cut = words[len(words)//2]
    joined = ' '.join(items)
    yield 'edit',split(joined[:cut.start()]+joined[cut.end():])
    yield 'loss',decode(drop(items))
    for mode,lookup in transforms.items():
        out = [lookup[x] for x in items]
        yield mode,decode(out)
        if mode=='mt':
            yield 'mt_loss',decode(drop(out))


def evaluate(work, rows, encode, quick, modes=("mt","rephrase")):
    docs = {d['id']:d for d in json.loads((work/'corpus.json').read_text())}
    transforms = {} if quick else {t:{x:y for l in ('ru','en')
        for x,y in json.loads((work/f'{l}-{t}.json').read_text()).items()} for t in modes}
    for r in rows:
        sentences = docs[r['id']]['sentences']
        original = split(' '.join(sentences))
        source = encode(original)
        code = book(len(source),r['method']!='plain')
        chosen = [sentences[i] for i in r['ids']]
        out = r['read'] = {}
        if 'rephrase' in transforms:
            r['changed'] = sum(' '.join(t.split())!=' '.join(transforms['rephrase'][t].split())
                               for t in chosen)
        for attack,parts in attacks(chosen,transforms):
            result = out[attack] = dict(length=len(parts),value=None)
            if not parts:
                continue
            vectors = encode(parts)
            if r['method']=='sum':
                try:
                    result['lexical'] = read(code,overlap(parts,original),8).value
                except ValueError:
                    result['lexical'] = None
            try:
                if r['method']=='blind':
                    result['value'] = blind.decode(vectors,8,r['seed'])
                else:
                    hit = read(code,vectors@source.T,8)
                    result['value'] = hit.value
                    result['corrected'] = hit.corrected
            except ValueError:
                pass
    return rows


def report(rows):
    for method in ('sum','plain','first','blind','lexical'):
        group = [r for r in rows if r['method']==('sum' if method=='lexical' else method)]
        name = 'lexical' if method=='lexical' else 'value'
        print(method,{mode:sum(r['read']['clean'].get(name)==r['value']==r['read'][mode].get(name)
                               for r in group) for mode in group[0]['read']})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('work', type=Path)
    cli.add_argument('encoder', type=Path)
    cli.add_argument('--quick', action='store_true')
    args = cli.parse_args()
    cache = Cache(args.encoder)
    t = perf_counter()
    rows = write(args.work,cache)
    print('write',len(rows),perf_counter()-t,flush=True)
    hits = evaluate(args.work,rows,cache,args.quick)
    report(hits)
    dump(args.work/('quick.json' if args.quick else 'trials.json'),hits)
