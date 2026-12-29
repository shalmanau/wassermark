"""Portable S68-split adapter. Only common.json and S50 runtime dependencies.

One Writer per answer. Readers use the pinned Qwen3 Lexicon, even for
Qwen2.5 / Fast text. Callers must preselect one language and one rule.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path

from wassermark.lexical_pivot import Lexicon, sample_key
from wassermark.pivot_sampling import Writer as BaseWriter
from wassermark.word_heads import Certificate
from wassermark.word_tracks import cutoffs, tail
from wassermark.wordcode import MIN_WORDS, words

COMMON_SHA256 = "d556a4c7cac02830f8c590061fac020031f578afd727150a843e4430835ec3cd"
BOS = "#"


def load_common(lang, path=None):
    if lang not in ("ru", "en"):
        raise ValueError("specify ru or en before reading")
    data = (Path(path) if path is not None else Path(__file__).with_name("common.json")).read_bytes()
    if hashlib.sha256(data).hexdigest() != COMMON_SHA256:
        raise ValueError("unverified S53 frequent group list")
    return frozenset((a,h) for a,h in json.loads(data)[lang])


class Writer(BaseWriter):
    def __init__(self, tok, key, seed, common, *, reuse=True):
        super().__init__(tok,key,seed,reuse=reuse)
        self.common = frozenset(common)

    def labels(self, prefix, options):
        events = self.project.project(prefix,options)[2]
        before = None
        for j, event in enumerate(events):
            if event is None:
                continue
            a, ids = event
            if len(ids) != 1 or (a,ids[0]) not in self.common:
                continue
            if before is None:
                terms = words(self.project.tok.decode(prefix,skip_special_tokens=False))
                if not terms or terms[-1] != a:
                    raise ValueError("inconsistent S50 projected head")
                before = terms[-2] if len(terms)>1 else BOS
            events[j] = (before+" "+a,ids)
        return events

    def draw(self, prefix, options, prob):
        if prefix is None or any(int(t)>=self.project.legacy.vocab for t in prefix):
            return super().draw(prefix,options,prob)
        return self.clocks.draw(self.labels(prefix,options),prob)


class Table:
    """Linear-time set changes. Index j names the right endpoint of an edge."""

    def __init__(self, terms, heads, common, value):
        self.terms = terms
        self.heads = heads
        self.common = common
        self.edges = [None]
        self.extra = [False]
        for j in range(1,len(terms)):
            a,h = terms[j-1],heads[j]
            self.extra.append((a,h) in common)
            self.edges.append(self.address(terms[j-2] if j>1 else BOS,a,h))
        self.groups = Counter(self.edges[1:])
        self.n = len(self.groups)
        self._grid = cutoffs(3)
        self._value = value
        self._scores = {}
        self.s = sum(self.points(e) for e in self.groups)

    def address(self,p,a,h):
        return ((p+" "+a) if (a,h) in self.common else a, (h,))

    def points(self,e):
        if e not in self._scores:
            self._scores[e] = bisect_right(self._grid,self._value(e))
        return self._scores[e]

    def clean(self):
        return tail(self.n,self.s) if len(self.terms)>=MIN_WORDS else 1.

    def changed(self,remove,create=()):
        """Only fully known edges belong in create."""
        delta = Counter(create)
        delta.subtract(self.edges[j] for j in remove)
        n,s = self.n,self.s
        for e,d in delta.items():
            previous = self.groups[e]
            after = previous+d
            if after<0:
                raise ArithmeticError("invalid edge removal")
            if bool(after) != bool(previous):
                sign = 1 if after else -1
                n += sign
                s += sign*self.points(e)
        return n,s

    def changes(self):
        m = len(self.terms)
        for i in range(m+1):
            # Insert before i. The new word may be the second left neighbour
            # of the old edge ending at i+1, even when i == 0.
            remove = [i] if 0 < i < m else []
            extra = int(i>0)+int(i<m)
            if i+1 < m and self.extra[i+1]:
                remove.append(i+1)
                extra += 1
            yield "ins",self.changed(remove),extra
        for i in range(m):
            remove = [j for j in (i,i+1) if 0 < j < m]
            changed = i+2 < m and self.extra[i+2]
            if changed:
                remove.append(i+2)
            n,s = self.changed(remove)
            yield "sub",(n,s),len(remove)
            create = []
            if 0 < i < m-1:
                create.append(self.address(self.terms[i-2] if i>1 else BOS,
                                           self.terms[i-1],self.heads[i+1]))
            if changed:
                create.append(self.address(self.terms[i-1] if i else BOS,
                                           self.terms[i+1],self.heads[i+2]))
            yield "del",self.changed(remove,create),0

    def certificate(self):
        m,n,s = len(self.terms),self.n,self.s
        clean = self.clean()
        if m < MIN_WORDS:
            return Certificate(m,n,s,clean,1.,1.,1.)
        bounds = {kind:{n:s} for kind in ("ins","del","sub")}
        for kind,(size,total),extra in self.changes():
            length = size+extra
            row = bounds[kind]
            row[length] = min(row.get(length,total),total)
        def worst(kind):
            return max(tail(length,total) for length,total in bounds[kind].items())
        return Certificate(m,n,s,clean,worst("del") if m>MIN_WORDS else 1.,
                           worst("sub"),worst("ins"))


class Reader:
    def __init__(self,lexicon,key,common):
        self.lexicon = lexicon if isinstance(lexicon,Lexicon) else Lexicon(lexicon)
        self.value = sample_key(key)
        self.common = frozenset(common)

    def table(self,text):
        terms = words(text)
        unique = {t:self.lexicon.path(t)[0] for t in dict.fromkeys(terms)}
        return Table(terms,[unique[t] for t in terms],self.common,self.value)

    def detect(self,text):
        return self.table(text).clean()

    def certify(self,text):
        return self.table(text).certificate()
