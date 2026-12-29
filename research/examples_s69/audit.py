"""Deterministic tests of the code, limits, negative controls and transferred sets."""

import argparse
from collections import Counter
import gc
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import resource
import time

from . import code as c
from .answer import extract, WORDS, KEYS
from .trial import cases, dump, JUDGES, QUESTIONS


def ball(values, g=c.G):
    outside = set(range(1,2*g+1))-values
    yield values
    for new in outside:
        yield values|{new}
    for old in values:
        yield values-{old}
        for new in outside:
            yield (values-{old})|{new}


def toy(g=4):
    all_ids = list(range(1,2*g+1))
    seen = 0
    for k in range(2,g+2):
        counter = Counter()
        for subset in combinations(all_ids,k):
            x = frozenset(subset)
            if c.shape(x)[1] == 1:
                counter.update(ball(x, g))
        for j in range(2*g+1):
            for subset in combinations(all_ids,j):
                y = frozenset(subset)
                assert counter[y] == c.overlap(k,*c.shape(y),g)
                seen += 1
    return seen


def v_kl(k, ell, g=c.G):
    """Count all ell-sets whose edit balls can reach a common observation."""
    if abs(k-ell) > 2:
        return 0
    # Representative for the k orbit.
    x = {1,2,*range(3,2*k-1,2)}
    assert len(x)==k
    d = Counter({(0,0,0):1})
    for i in range(g):
        dst = Counter()
        for opt in c.OPTIONS[i]:
            a = len(opt)
            b = int(a==2)
            v = len(x.intersection(opt))
            for (s,r,h),n in d.items():
                if s+a<=ell and r+b<=1:
                    dst[s+a,r+b,h+v] += n
        d = dst
    assert sum(n for (s,r,h),n in d.items() if s==ell and r==1)==c.cardinality(ell,g)
    return sum(n for (s,r,h),n in d.items()
               if s==ell and r==1 and h>=max(k,ell)-2)


def survival(k, volumes):
    logs = (math.log1p(-v/c.cardinality(ell)) * (c.SHORT[ell]-(ell==k))
            for ell,v in volumes.items())
    return math.exp(sum(logs))


def independent():
    result = {}
    for k in c.SHORT:
        hits = {ell:v_kl(k,ell) for ell in c.SHORT}
        individual = {}
        for j in range(k-1,k+2):
            for r in range(3):
                if c.overlap(k,j,r):
                    individual[f"{j}/{r}"] = survival(
                        k,{ell:c.overlap(ell,j,r) for ell in c.SHORT})
        result[k] = dict(volumes=hits, certified=survival(k,hits), single=individual)
    return result


def numeric():
    maxima = {}
    for k in range(2,28):
        cap = c.cardinality(k)
        b,j,r = max((c.overlap(k,j,r),j,r) for j in range(k-1,k+2) for r in range(j//2+1))
        plain = math.comb(2*c.G,k)
        plain_max = max(1+k*(2*c.G-k),2*c.G-k+1,k+1)
        maxima[k] = dict(legal=cap, orbit=[j,r], ancestors=b, max_one_size=cap//(1000*b),
                         plain=plain, plain_max=plain//(1000*plain_max))
    prices = {}
    for j in range(5,29):
        for r in range(3):
            p = c.price(j,r,True)
            if p:
                prices[f"{j}/{r}"] = dict(probability=float(p), exact=str(p))
                assert p*1000 <= 1
    return dict(maxima=maxima, prices=prices, independent=independent(), toy=toy())


def test_rank():
    size = 0
    for raw in [None]+[bytes([x]) for x in range(256)]+[v.to_bytes(2,'big') for v in range(65536)]:
        assert c.unpack(*c.pack(raw)) == raw
        size += 1
    return size


def test_all(index):
    counts = Counter()
    for key,i,raw,k,values,lang,text in cases(index):
        assert extract(text) == values, key
        assert extract(" ".join(reversed([w for w in WORDS.findall(text) if w.isalpha()]))) == values
        # Alias names, counts and duplicated mentions must not matter.
        counts["clean"] += 1
        if lang == "en":
            continue
        book = c.Book(index,69000+i)
        for y in ball(values):
            rd = book.read(y)
            assert rd is not None and rd.raw==raw and rd.recovered==values
            counts[f"{k}:minus{len(values-y)}_plus{len(y-values)}"] += 1
    return dict(counts)


def negative(index):
    result = {}
    for seed in range(69991,69994):
        book, rng = c.Book(index,seed), random.Random(100000+seed)
        result[seed] = d = {}
        for k in c.SHORT:
            accepted = 0
            for _ in range(4096):
                pair,*single = rng.sample(range(c.G),k-1)
                y = {2*pair+1, 2*pair+2, *(2*x+1+rng.getrandbits(1) for x in single)}
                assert c.shape(y)==(k,1)
                accepted += book.read(y) is not None
            d[k] = dict(hits=accepted,n=4096,expectation=4096*float(c.price(k,1)))
    return result


def technical():
    start = time.process_time()
    idx = c.Index(True)
    totals = {k:idx.total(k) for k in idx.modes}
    elapsed = time.process_time()-start
    rng = random.Random(69920)
    n = 0
    for k in idx.modes:
        for i in (0, idx.modes[k]-1, idx.total(k)-1):
            assert idx.rank(idx.unrank(k,i)) == i
    for size in range(3,9):
        for raw in (bytes(size), b"\xff"*size,
                    (b"\x00"+rng.randbytes(size-2)+b"\x00"),rng.randbytes(size)):
            book = c.Book(idx,69920+n)
            values = book.write(raw)
            alien = min(set(range(1,119))-values)
            drop = min(values)
            for y in (values, values|{alien},values-{drop},(values-{drop})|{alien}):
                assert book.read(y).raw==raw
            n += 1
    # Full-layer totals independently validate the two-limb implementation.
    for k in c.MODES:
        low = sum(map(int,idx.lo[0,k-2,1].flat))
        high = sum(map(int,idx.hi[0,k-2,1].flat))
        assert low+(high<<64)==c.cardinality(k)
    return dict(target_counts=totals,checks=n*4,cpu=elapsed,
                bytes=idx.lo.nbytes+idx.hi.nbytes)


def timings(index):
    book = c.Book(index,69001)
    docs = [(c.Book(index,69000+i),text) for _,i,_,_,_,_,text in cases(index)]
    start = time.process_time()
    n = 0
    for _ in range(20):
        for b,text in docs:
            assert b.read(extract(text))
            n += 1
    read = (time.process_time()-start)/n
    start = time.process_time()
    for _ in range(n):
        book.write(b"hu")
    return dict(read_ms=1000*read,write_set_ms=1000*(time.process_time()-start)/n,n=n)


def numerical_run(folder):
    data = numeric()
    data["bijection"] = test_rank()
    data["technical"] = technical()
    gc.collect()
    start = time.process_time()
    index = c.Index()
    data["short"] = dict(cpu=time.process_time()-start,bytes=index.lo.nbytes,**timings(index))
    data["all"] = test_all(index)
    data["negative"] = negative(index)
    data["peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(folder/"numerical.json",data)
    for k in ("short","technical","all","negative","peak_rss_kb"):
        print(k,data[k])


def removed_first(text):
    words = WORDS.findall(text.casefold().replace("ё","е"))
    for i,w in enumerate(words):
        if w in KEYS:
            return extract(" ".join(words[:i]+words[i+1:]))
    return extract(text)


def judgement(y, source, book, raw):
    got = book.read(y)
    return dict(missing=sorted(source-y),extra=sorted(y-source),
                exact=bool(got and got.raw==raw and got.recovered==y),
                erasure=bool(got and got.raw==raw and not y-source and len(source-y)<=1),
                correct=bool(got and got.raw==raw), wrong=bool(got and got.raw!=raw))


def check_text(text, source, book, raw):
    m = judgement(extract(text),source,book,raw)
    d = judgement(removed_first(text),source,book,raw)
    return {**m,"delete_first":d["correct"], "delete_wrong":d["wrong"]}


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def audit_texts(root, folder):
    records, aggr, blind, marian, meta = [], {}, {}, {}, {}
    for j in JUDGES:
        path = root/"blind"/j/"grades.json"
        meta[j] = hashlib.sha256(path.read_bytes()).hexdigest()
        grades = load(path)
        keys = load(root/"blind"/(j+".json"))
        assert [x["id"] for x in grades]==list(range(1,5))
        for z, row in zip(keys, grades, strict=True):
            blind[z] = dict(judge=j,**row)
    for lang in QUESTIONS:
        data = load(root/f"marian-{lang}.json")
        meta[lang] = data["meta"]
        marian.update(data["outputs"])
    idx = c.Index()
    for key,i,raw,k,values,lang,source in cases(idx):
        book = c.Book(idx, 69000+i)
        record = dict(key=key,seed=69000+i,raw=raw.hex(),ids=sorted(values),lang=lang,
                      source=source,marian=marian[key])
        channels = ["marian"]
        if key in blind:
            record.update(blind[key])
            channels.extend(("translated","retell"))
            if record["grade"] == "1111":
                aggr.setdefault("quality",Counter())[str(k)] += 1
        record["checks"] = {}
        for channel in channels:
            m = check_text(record[channel],values,book,raw)
            record["checks"][channel] = m
            tgt = channel+"-"+str(k)+("-"+lang if channel=="marian" else "")
            a = aggr.setdefault(tgt,Counter())
            a["n"] += 1
            a.update({x:int(v) for x,v in m.items() if isinstance(v,bool)})
        records.append(record)
    assert len(blind)==12 and len(marian)==48
    dump(folder/"outputs.json",records)
    dump(folder/"summary.json",dict(meta=meta,results=aggr))
    for k,v in sorted(aggr.items()):
        print(k,dict(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--translations", type=Path)
    a = p.parse_args()
    if a.translations:
        audit_texts(a.translations, a.out)
    else:
        numerical_run(a.out)
