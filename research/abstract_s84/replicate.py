"""Generate held-out trials or read an independent worker's free retellings."""
import argparse
import json
from pathlib import Path
import random

from . import corpus
from .trial import Cache, dump
from .retrieval import search
from wassermark.abstract_code import book, read, split


def prepare(work, snapshot, cache):
    old = corpus.select(snapshot)
    # Restart selection after excluding every article of the first series.
    skip = {int(d['id'].split('-')[1]) for d in old}
    old_ids = corpus.S75
    try:
        corpus.S75 = old_ids | skip
        articles = corpus.select(snapshot)
    finally:
        corpus.S75 = old_ids
    dataset, exposed, ratings = [], [], []
    rng = random.Random(8402)
    for lang in ('ru','en'):
        for d in [a for a in articles if a['lang']==lang][:8]:
            assert d['url'] not in {a['url'] for a in old}
            source = split(' '.join(d['sentences']))
            code = book(len(source))
            value = rng.randrange(256)
            ids = code.select(cache(source),value,8)
            text = ' '.join(source[i] for i in ids)
            clean = read(code,cache(split(text)) @ cache(source).T,8).value
            dataset.append(dict(id=d['id'],url=d['url'],source=source,ids=ids,value=value,clean=clean))
            exposed.append(dict(id=d['id'],summary=text))
            ratings.append(dict(no=len(ratings),source=source,summary=text))
    dump(work/'check.json',dataset)
    dump(work/'exposed.json',exposed)
    dump(work/'rate.json',ratings)


def evaluate(work,cache):
    docs = json.loads((work/'check.json').read_text())
    answers = {x['id']:x['text'] for x in json.loads((work/'reworded.json').read_text())}
    assert len(answers)==len(docs)==16
    rows = []
    for i,d in enumerate(docs):
        obs = split(answers[d['id']])
        match = search(d['source'],obs,cache)
        other = docs[i//8*8+(i+1)%8]
        wrong = search(other['source'],obs,cache)
        rows.append(dict(**{k:v for k,v in d.items() if k!='source'},
                         length=len(obs),predictions=match,wrong=wrong))
        print(i,d['id'],match,d['value'],flush=True)
    dump(work/'replication.json',rows)
    for mode in ('predictions','wrong'):
        for name in rows[0][mode]:
            print(mode,name,sum(x[mode][name]==x['value']==x['clean'] for x in rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('work',type=Path)
    cli.add_argument('encoder',type=Path)
    cli.add_argument('--snapshot',type=Path)
    args = cli.parse_args()
    cache = Cache(args.encoder)
    if args.snapshot:
        prepare(args.work,args.snapshot,cache)
    else:
        evaluate(args.work,cache)
