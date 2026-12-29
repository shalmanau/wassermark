"""Public aggregates only. No corpus text, token sequences or labels are persisted."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import resource
from statistics import median, mean
from time import process_time

import numpy as np

from wassermark.wordcode import words
from research.word_code_s79.codec import Book as SparseBook, SearchLimit
from .blind import SEED
from .morph import MODES
from .news import check, save, valid, unserial
from .reader import Book, minimum, demo_shift
from .search import Exact, coverage, dimensions, restore, sparse, targets
from .stream import PROFILES, donor, read

OTHER = "8d21cc9fe2192c9d5ffef4d2aa7db01b4fb3061d28bd5279bc7500aad5d2c80e"
SEEDS = range(SEED,SEED+8)
GOALS = ("mark","h","ш","hu",104)


def edits(seq,doc):
    i = (37*(doc-1)+7)%len(seq)
    repl = donor(seq,i)
    assert seq[i]!=repl
    return (seq[:i]+[repl]+seq[i+1:],seq[:i]+[repl]+seq[i:],seq[:i]+seq[i+1:])


def validate(source,after,doc,read_it,value):
    seq = words(after)
    assert valid(source,after)
    assert read_it(after)==read_it(" ".join(seq))==value
    result = []
    for changed in edits(seq,doc):
        got = read_it(" ".join(changed))
        result.append("-" if got is None else "+" if got==value else "!")
    return "".join(result)


def other(rows,seed,style,source,doc,budget):
    book = SparseBook(seed,mode="adaptive",weights=style)
    start = process_time()
    try:
        info = book.analyze(rows,'h',budget)
    except SearchLimit:
        return dict(goal='h',written=False,covered=0,modulus=book.p,limit=True)
    rec = dict(goal='h',written=info.result is not None,modulus=book.p,
               covered=info.fractions[1 if style=='equal' else 8],
               cpu=round(process_time()-start,7),limit=False)
    if info.result is not None:
        res = info.result
        assert len(res.positions)*5<=res.words
        flags = validate(source,res.text,doc,book.read,'h')
        rec.update(edits=res.edits,noise=flags,read_words=len(res.positions))
    return rec


def trial(rows,seed,pr,source,doc,budget,dim):
    z = demo_shift(seed,pr.p)
    book = Book("pairs",seed,pr.p)
    dense = Exact(book,rows)
    if seed==SEED:
        assert np.array_equal(dense.costs,minimum(book,rows))
    for goal in GOALS:
        if goal not in pr.values():
            continue
        band = targets(pr,goal,z)
        used = coverage(dense.costs,budget,len(band))
        assert used<=min(dim["n"]*len(band),book.p)
        best = dense.choose(budget,band)
        start = process_time()
        if max(dim['a'],dim['b'])<=30000:
            found = sparse(Book("pairs",seed,pr.p),rows,budget,dim['cut'],band)
        else:
            found = Exact(Book("pairs",seed,pr.p),rows).choose(budget,band)
        elapsed = process_time()-start
        assert found==best
        rec = dict(goal=goal,written=best is not None,modulus=book.p,covered=used,
                   cpu=round(elapsed,7))
        if best is not None:
            price,path = best
            after = restore(rows,path)
            assert price==sum(row[j].edits for row,j in zip(rows,path))
            rec.update(edits=price,noise=validate(source,after,doc,lambda t:read(t,seed,pr,z),goal))
        yield rec


def run(home):
    check(Path(__file__).parent.parent/"word_code_s79"/"codec.py",OTHER)
    records = []
    for entry in json.loads((home/"private.json").read_text()):
        doc,source = entry['id'],entry['text']
        print('window',doc,flush=True)
        budget = len(words(source))//4
        for mode in MODES:
            rows = unserial(entry['variants'][mode])
            dim = dimensions(rows,budget)
            for seed in SEEDS:
                conditions = dict(doc=doc,mode=mode,seed=seed)
                for pr in PROFILES:
                    for rec in trial(rows,seed,pr,source,doc,budget,dim):
                        records.append(dict(profile=pr.name,**conditions,**rec))
                for style in ('equal','short'):
                    rec = other(rows,seed,style,source,doc,budget)
                    records.append(dict(profile=f"S79-{style}",**conditions,**rec))
    return records


def aggregate(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['mode'],r['profile'],r['goal']].append(r)
    result = []
    for (mode,profile,goal),grp in groups.items():
        hits = [r for r in grp if r['written']]
        tmp = dict(mode=mode,profile=profile,goal=goal,n=len(grp),hits=len(hits),
                   limits=sum(r.get('limit',False) for r in grp),
                   by_doc=[sum(r['written'] for r in grp if r['doc']==i) for i in range(1,7)],
                   coverage=mean(x['covered']/x['modulus'] for x in grp),
                   by_doc_coverage=[mean(x['covered']/x['modulus'] for x in grp
                                         if x['doc']==i) for i in range(1,7)],
                   noise=[dict(Counter(r['noise'][i] for r in hits)) for i in range(3)])
        if hits:
            tmp['edits'] = median(r['edits'] for r in hits)
        result.append(tmp)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('home',type=Path)
    home = cli.parse_args().home
    start = process_time()
    rows = run(home)
    summary = aggregate(rows)
    records = dict(cpu=round(process_time()-start,3),max_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   s79=OTHER,rows=rows)
    (home/'trials.json').write_text(json.dumps(records,separators=(',',':'),ensure_ascii=False)+'\n')
    save(home/'summary.json',summary)
    for r in summary:
        if r['goal']=='h':
            print(r['mode'],r['profile'],r['hits'],r['by_doc'],round(r['coverage'],7),r['noise'])
