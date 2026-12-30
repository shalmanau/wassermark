"""S85 run. Uses the S84 frozen inputs and translation cache."""
import argparse
import json
from pathlib import Path
import random
import re

from wassermark.abstract_dense import codebook,read
from wassermark.abstract_code import split
from .trial import attacks, dump, Cache, HERE


def load(path):
    return json.loads(path.read_text())


def prepare(work):
    docs = load(work/'corpus.json')
    values = {r['id']:r['value'] for r in load(work/'write.json')
              if r['method']=='sum' and r['seed']==2027}
    rows,review = [],[]
    for doc in docs:
        source = split(' '.join(doc['sentences']))
        value = values[doc['id']]
        ids = codebook(source)[value]
        parts = [source[i] for i in ids]
        rows.append(dict(id=doc['id'],lang=doc['lang'],value=value,n=len(source),
                         ids=ids,words=len(' '.join(parts).split()),
                         original_words=len(' '.join(source).split())))
        for method,items in [('dense',parts),('lead',source[:len(ids)])]:
            review.append(dict(id=doc['id'],source=source,summary=' '.join(items),method=method))
    random.Random(8501).shuffle(review)
    dump(work/'dense_review.json',[dict(no=i,source=r['source'],summary=r['summary'])
                                   for i,r in enumerate(review)])
    dump(work/'dense_mapping.json',[dict(no=i,id=r['id'],method=r['method'])
                                    for i,r in enumerate(review)])
    return rows,docs


def replace(parts, lang):
    text = ' '.join(parts)
    words = list(re.finditer(r'\b[^\W\d_]+\b',text))
    mid = words[len(words)//2]
    new = 'слово' if lang=='ru' else 'word'
    if mid.group().isupper():
        new = new.upper()
    elif mid.group()[0].isupper():
        new = new.capitalize()
    return split(text[:mid.start()]+new+text[mid.end():])


def evaluate(work, directory, rows, docs):
    encode = Cache(directory)
    for row,doc in zip(rows,docs,strict=True):
        source = split(' '.join(doc['sentences']))
        vectors = encode(source)
        book = codebook(source)
        cache = work/(row['lang']+'-mt.json')
        transforms = {'mt':load(cache)}
        pieces = [doc['sentences'][i] for i in row['ids']]
        out = row['read'] = {}
        conditions = dict(attacks(pieces,transforms))
        conditions['replace'] = replace(pieces,row['lang'])
        for attack, text in conditions.items():
            try:
                out[attack] = read(book,encode(text) @ vectors.T)
            except ValueError:
                out[attack] = None
    dump(HERE/'dense_results.json', rows)


def quality(work, rows):
    ratings = work/'dense_ratings.json'
    if ratings.exists():
        mapping = load(work/'dense_mapping.json')
        reviews = load(ratings)
        assert sorted(r['no'] for r in reviews) == list(range(len(mapping)))
        judged = []
        for review in sorted(reviews,key=lambda r:r['no']):
            ref = mapping[review['no']]
            assert review['main'] in (0,1) and review['flow'] in (0,1)
            judged.append(dict(**ref,main=review['main'],flow=review['flow'],note=review['note']))
        dump(HERE/'dense_grades.json',judged)
    else:
        judged = load(HERE/'dense_grades.json')
    for method in ('dense','lead'):
        accepted = {g['id'] for g in judged if g['method']==method and g['main'] and g['flow']}
        print(method,len(accepted), 'accepted')
        if method=='dense':
            for test in ('clean','edit','loss','mt','mt_loss','replace'):
                print(test,sum(r['id'] in accepted and
                               r['read']['clean']==r['value']==r['read'].get(test)
                               for r in rows))


def report(rows):
    for group in ('ru','en','all'):
        subset = [r for r in rows if group in ('all',r['lang'])]
        print(group, 'retained', sum(len(r['ids'])/r['n'] for r in subset)/len(subset),
              'words', sum(r['words']/r['original_words'] for r in subset)/len(subset))
        for test in ('clean','edit','loss','mt','mt_loss','replace'):
            valid = [r for r in subset if test in r['read']]
            ok = sum(r['read']['clean']==r['value']==r['read'][test] for r in valid)
            declines = sum(r['read'][test] is None for r in valid)
            print(test, ok, '/',len(valid),'declined',declines)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('work', type=Path)
    cli.add_argument('--encoder',type=Path)
    cli.add_argument('--report',action='store_true')
    args = cli.parse_args()
    records,docs = prepare(args.work)
    if args.encoder:
        evaluate(args.work,args.encoder,records,docs)

    if args.report:
        records = load(HERE/'dense_results.json')
        report(records)
        quality(args.work, records)
