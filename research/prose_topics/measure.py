"""One fixed prefix per public source. Persist only aggregates, no public-corpus text."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import math
import re
import resource
import statistics
from time import process_time
import unicodedata
import zipfile

from wassermark.prose_topics import _fold
from .legacy import _occurrences, topics
from .review import HERE, save

FILES = {
    'danet': ('DaNetQA.zip', 'b5b4bcfe17e1eb16aa13a7aab4ca088871e27b0851468e9a07b9b528bb42fb96'),
    'gazeta': ('gazeta.parquet', 'db72251f11b33a7d69a7de709a4026a19de04f8039ad3ef1696986ba13a6d959'),
}
WORD = re.compile('[^\\W\\d_]+')
CYR = re.compile('[а-яё]+', re.I)
END = re.compile(r'[.!?][»”"]?(?=\s|$)|\Z')
BAD = re.compile(r'(?:^|\n)\s*(?:[-*#>•]|\d+[.)]\s)|https?://|www\.|\x60|\*\*|'
                 r'(?<!\S)(?:[•*#]|\d+[.)])\s+|[{}]', re.I)


def public(path, name):
    file, expected = FILES[name]
    src = path/file
    with src.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != expected:
            raise ValueError('Different source revision')
    if name == 'danet':
        with zipfile.ZipFile(src) as z, z.open('DaNetQA/test.jsonl') as f:
            for t in f:
                yield json.loads(t)['passage']
    elif name == 'gazeta':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(src).iter_batches(batch_size=64,columns=['text'],use_threads=False):
            yield from batch.column(0).to_pylist()


def prefix(t):
    if not t:
        return None
    t = unicodedata.normalize("NFKC",t.strip())
    for mark in END.finditer(t):
        span = t[:mark.end()]
        words = WORD.findall(span)
        if len(words) >= 80:
            if (len(words) <= 150 and not BAD.search(span)
                    and sum(bool(CYR.fullmatch(w)) for w in words) >= .8*len(words)):
                return span
            return None
    return None


def sample(path, name, size=200):
    seen = set()
    for i, t in enumerate(public(path,name)):
        s = prefix(t)
        if s:
            key = ' '.join(s.casefold().replace('ё','е').split())
            if key not in seen:
                seen.add(key)
                yield i, s
                if len(seen) == size:
                    return


def wilson(k, n):
    z = 1.959963984540054
    a = z*z
    center = (k+.5*a)/(n+a)
    dist = z*math.sqrt(k*(1-k/n)+.25*a)/(n+a)
    return dict(k=k, n=n, rate=k/n, lo=max(0.,center-dist), hi=min(1.,center+dist))


def metrics(text):
    t = process_time()
    terms = topics(text)
    cpu = process_time()-t
    assert len(terms) == len(set(map(_fold,terms))) <= 64
    raw = {_fold(w) for _,_,w,_ in _occurrences(text,generic=True)}
    return dict(words=len(WORD.findall(text)),raw=len(raw),nouns=len(terms),seconds=cpu)


def aggregate(rows):
    out = {'n':len(rows)}
    for k in ('words','raw','nouns','seconds'):
        a = sorted(r[k] for r in rows)
        out[k] = dict(min=a[0], median=statistics.median(a), mean=statistics.mean(a),
                      p95=a[math.ceil(.95*len(a))-1], max=a[-1])
    out['distribution'] = dict(sorted(Counter(r['nouns'] for r in rows).items()))
    out['coverage'] = {k:wilson(sum(r['nouns']>=k for r in rows), len(rows))
                        for k in (16,17,18,20,22)}
    return out


def measure(path):
    started = process_time()
    result = dict(versions={k:version(k) for k in ('pymorphy3','pymorphy3-dicts-ru')})
    for name in ('fiction','danet','gazeta'):
        if name == 'fiction':
            items = [(r['id'],r['text']) for r in json.loads((HERE/'fiction.json').read_text())]
        else:
            items = list(sample(path,name))
        rows = [metrics(text) for _, text in items]
        agg = aggregate(rows)
        agg['last_index'] = items[-1][0]
        if name == 'fiction':
            agg['rows'] = rows
        print(name, agg['nouns'], agg['coverage'][18], flush=True)
        result[name] = agg
    result.update(total_cpu=process_time()-started, rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'counts.json')
    args = parser.parse_args()
    save(args.out,measure(args.source))
