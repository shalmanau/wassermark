"""Publish paired counts, not source sentences or extracted words."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import process_time

from wassermark.prose_topics import topics
from .measure import HERE, WORD, sample, FILES, save
from .longer import other, longer, identify


def more(path, name, regular):
    seen = {identify(t) for _, t in regular}
    rows = []
    for i, t in other(path, name):
        s = longer(t)
        if not s:
            continue
        key = identify(s)
        if key in seen:
            continue
        seen.add(key)
        rows.append((i,s))
        if len(rows) == 100:
            break
    return rows


def vector(rows, reference):
    out = dict(index=[], words=[], k=[], k3=[])
    for i, t in rows:
        first = topics(t, legacy=True)
        final = topics(t)
        assert set(final) <= set(first), i
        out['index'].append(i)
        out['words'].append(len(WORD.findall(t)))
        out['k'].append(len(first))
        out['k3'].append(len(final))
    assert {str(k):v for k,v in Counter(out['k']).items()} == reference['distribution']
    return out


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('source',type=Path)
    arg.add_argument('--out',type=Path,default=HERE/'count_vectors.json')
    args=arg.parse_args()
    start=process_time()
    before = json.loads((HERE/'counts.json').read_text())
    large = json.loads((HERE/'longer.json').read_text())
    results={}
    for name in FILES:
        main= list(sample(args.source,name))
        results[name] = vector(main, before[name])
        results[name+'_long'] = vector(more(args.source,name,main), large[name]['long'])
    for k,d in results.items():
        print(k,[(z, *(sum(x>=z for x in d[col]) for col in ('k','k3'))) for z in (16,17,18,20,22)])
    save(args.out,results)
    print(process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
