"""Small public word/previous-word predictor. Neither a model nor prompts at read time."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import islice
import math

import numpy as np

from research.prose_token.fit import DATA
from wassermark.wordcode import words


PAIRS = 65536
WEIGHT_FEATURES = 20


class Counts:
    def __init__(self, tok):
        self.single = Counter()
        self.head = Counter()
        self.pair = Counter()
        self.prev_head = Counter()
        self.total = 0

        @lru_cache(maxsize=160000)
        def profile(w):
            ids = tok.encode(" "+w, add_special_tokens=False).ids
            first = tok.decode(ids[:1],skip_special_tokens=False).strip().rstrip("\ufffd")
            return ids[0],len(ids),len(first)

        self.profile = profile

    def add(self,text):
        previous = ""
        for w in words(text):
            h,_,_ = self.profile(w)
            self.single[w] += 1
            self.head[h] += 1
            self.pair[previous,w] += 1
            self.prev_head[previous,h] += 1
            self.total += 1
            previous = w
        self.single[""] += 1

    def features(self,text):
        stream = words(text)
        if not stream:
            return np.empty((0,WEIGHT_FEATURES+10))
        rows = []
        prev = ""
        for i,w in enumerate(stream):
            h,n,t = self.profile(w)
            m = len(w)
            freq, any_head = self.single[w], self.head[h]
            z, u = math.log1p(freq),math.log1p(any_head)
            previous = self.single[prev]
            bigram, class_pair = self.pair[prev,w], self.prev_head[prev,h]
            pword = (bigram+4*(freq+1)/(self.total+1))/(previous+4)
            phead = (class_pair+4*(any_head+1)/(self.total+1))/(previous+4)
            this = [i==0, i==1, i==len(stream)-1, (i+.5)/len(stream),
                    w[0].isascii(), m, math.log(m), m==1, m==2, n, n==1, n==2,
                    t,t/m,z,u,u-z, freq==0, freq<=3, z*z]
            future = [len(prev), math.log1p(previous),math.log1p(bigram),math.log1p(class_pair),
                      bigram==0, class_pair==0,pword,phead,math.log(pword)-z,math.log(phead)-u]
            assert len(this)==WEIGHT_FEATURES and len(future)==10
            rows.append(this+future)
            prev = w
        return np.array(rows,dtype=float)

    def report(self):
        return dict(total=self.total, words=len(self.single)-1, heads=len(self.head),
                    bigrams=len(self.pair), combos=len(self.prev_head))


def corpus(tok,path):
    import pyarrow.parquet as pq
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=DATA:
            raise ValueError("unexpected OPUS-100 en-ru revision")
    source = pq.ParquetFile(path)
    stream = (r["translation"] for b in source.iter_batches(1024,use_threads=False)
              for r in b.to_pylist())
    out = Counts(tok)
    for row in islice(stream,PAIRS):
        for language in ("ru","en"):
            out.add(row[language])
    return out


@dataclass
class Fit:
    neighbor: bool
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    baseline: float

    @staticmethod
    def train(x,y, *, neighbor):
        x = x if neighbor else x[:,:WEIGHT_FEATURES]
        center = x.mean(axis=0)
        scale = np.maximum(1e-12,x.std(axis=0))
        z = np.clip((x-center)/scale,-4.,4.)
        z = np.column_stack((np.ones(len(z)),z))
        mat = z.T@z
        mat[1:,1:] += .02*len(z)*np.eye(z.shape[1]-1)
        return Fit(neighbor,center,scale,np.linalg.solve(mat,z.T@y),float(y.mean()))

    def design(self,x):
        view = x if self.neighbor else x[:,:WEIGHT_FEATURES]
        return np.clip((view-self.center)/self.scale,-4.,4.)

    def raw(self,x):
        return self.beta[0]+self.design(x)@self.beta[1:]

    def weights(self,x):
        return quantize(self.raw(x),self.baseline)

    def params(self):
        return dict(neighbor=self.neighbor, center=self.center.tolist(),scale=self.scale.tolist(),
                    beta=self.beta.tolist(),baseline=self.baseline)


def quantize(y,m):
    if m<=0:
        return np.ones(len(y),dtype=int)
    return (y>=m/3.).astype(int)+(y>=m).astype(int)
