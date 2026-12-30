"""Measure available form changes, before message or semantic validation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import json
import re
from .pilot import tasks


def words(s):
    return tuple(re.findall(r"[^\W_]+",s.lower().replace("ё","е")))


def measure(corpus, results, log=None):
    rows = {r['id']:r for r in tasks(json.loads(corpus.read_bytes()))}
    out = [json.loads(s) for s in results.read_text().splitlines()]
    assert len(rows)==len(out) and {r['id'] for r in out}==set(rows)
    stats = defaultdict(Counter)
    options = defaultdict(lambda:defaultdict(set))
    pairs = []
    for r in sorted(out, key=lambda a:a['id']):
        doc,i,k = r['id'].split('/')
        stats[doc][f'count{k}']+=1
        if r['capped']:stats[doc]['capped']+=1; continue
        s = rows[r['id']]['input']
        t = r['text'].strip()
        a,b = words(s), words(t)
        if not b or a==b:continue
        stats[doc][f'distinct{k}']+=1
        if Counter(a)==Counter(b):
            stats[doc][f'matched{k}']+=1
            if k!='2':options[doc][i,'order'].add(b)
            options[doc][i,'exact'].add(b)
            pairs.append({'id':r['id'],'from':s,'to':t})
        if k=='2' or Counter(a)==Counter(b):
            options[doc][i,'any'].add(b)
    if log is not None:log.write_text(json.dumps(pairs,ensure_ascii=False,indent=2)+'\n')
    def aggregate(d,k):
        return round(sum(math.log2(1+len(v)) for (_,j),v in options[d].items() if j==k),3)
    return {d:dict(c,bits_order=aggregate(d,'order'),bits_exact=aggregate(d,'exact'),bits_free=aggregate(d,'any'))
            for d,c in sorted(stats.items())}

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for arg in ('corpus','results','pairs','report'):cli.add_argument(arg,type=Path)
    opt = cli.parse_args()
    res = measure(opt.corpus,opt.results,opt.pairs)
    opt.report.write_text(json.dumps(res,indent=2)+'\n')
    for doc,metrics in res.items():
        print(doc,*[metrics[key] for key in ('count0','bits_order','bits_exact','bits_free')])
