"""Reproduce the two K sets and measure support on separate longer passages."""
import argparse
import json
from pathlib import Path
import resource
import statistics
from time import process_time
import unicodedata
import zipfile

from .derived import derived
from .measure import HERE, sample, public, topics, save, aggregate, metrics, FILES, WORD, CYR, END, BAD


def longer(t):
    if not t:
        return None
    t = unicodedata.normalize("NFKC",t.strip())
    for mark in END.finditer(t):
        span = t[:mark.end()]
        words = WORD.findall(span)
        if len(words) >= 120:
            if (len(words) <= 150 and not BAD.search(span)
                    and sum(bool(CYR.fullmatch(w)) for w in words) >= .8*len(words)):
                return span
            return None
    return None


def other(path, name):
    if name == 'danet':
        # The complete archive has just been checked by sample().
        with zipfile.ZipFile(path/FILES[name][0]) as z, z.open('DaNetQA/train.jsonl') as f:
            for i, t in enumerate(f):
                yield i, json.loads(t)['passage']
    elif name == 'gazeta':
        for i, t in enumerate(public(path,name)):
            if i > 1000:
                yield i, t


def identify(t):
    # Compare exactly the first 80 alphabetic words within and across sets.
    return tuple(WORD.findall(t.casefold().replace("ё","е"))[:80])


def profile(path, name):
    original = list(sample(path,name))
    seen = {identify(t) for _, t in original}
    same, k1, k2 = 0, [], []
    for i, t in original:
        # Alternate timing order. The first call also loads the dictionary.
        methods = [(topics,k1),(derived,k2)]
        if len(k1)%2:
            methods.reverse()
        values = []
        for method, cache in methods:
            start = process_time()
            words = method(t)
            cache.append(process_time()-start)
            values.append(sorted(words))
        same += values[0] == values[1]
    other_rows = []
    skipped = 0
    for i,t in other(path,name):
        span = longer(t)
        if not span:
            continue
        key = identify(span)
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        other_rows.append(metrics(span))
        if len(other_rows)==100:
            break
    return dict(initial_n=len(original), same=same,
                k1_median_ms=1000*statistics.median(k1),k2_median_ms=1000*statistics.median(k2),
                skipped=skipped, last_index=i,
                long=aggregate(other_rows) if other_rows else None)


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('source',type=Path)
    arg.add_argument('--out',type=Path,default=HERE/'longer.json')
    args=arg.parse_args()
    start=process_time()
    out={}
    for name in FILES:
        d=profile(args.source,name)
        out[name]=d
        print(name,d['same'],d['k1_median_ms'],d['k2_median_ms'],
              d['long']['nouns'] if d['long'] else None,flush=True)
    out.update(total_cpu=process_time()-start, rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(args.out,out)
