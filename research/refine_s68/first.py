"""S68 first-occurrence reader, an alternate diagnostic for the split writer.

For one fixed lexicon the clean reader and one-edit certificate are linear in
the number of words. The latter also depends on the maximum hot-group degree.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict

from wassermark.word_tracks import cutoffs
from wassermark.wordcode import words

from .adapter import BOS, Reader as SplitReader, Table as SplitTable


class Table:
    """Entries j are edges ending at word j (zero-based). A hole is never a word."""

    clean = SplitTable.clean
    certificate = SplitTable.certificate

    def __init__(self, terms, heads, common, value):
        self.terms, self.heads, self.common = terms, heads, common
        self.grid = cutoffs(3)
        self.value = value
        self.scores = {}
        self.edges = [None]
        self.positions = defaultdict(list)
        self.initial = {}
        self.left = defaultdict(list)
        self.right = defaultdict(list)
        for j in range(1,len(terms)):
            pair = terms[j-1], heads[j]
            self.edges.append(pair)
            self.positions[pair].append(j)
            if pair in self.initial:
                continue
            self.initial[pair] = self.entry(j, pair, terms[j-2] if j>1 else BOS)
            if pair in common:
                self.left[pair[0]].append(pair)
                self.right[pair[1]].append(pair)
        self.n = len(self.initial)
        self.s = sum(row[2] for row in self.initial.values())

    def entry(self, j, pair, before):
        # The missing penultimate context has zero as conservative score.
        if pair not in self.common:
            before = ''
        if before is None:
            return j, before, 0
        a, h = pair
        event = ((before+' '+a) if before else a, (h,))
        if event not in self.scores:
            self.scores[event] = bisect_right(self.grid, self.value(event))
        return j, before, self.scores[event]

    def recalculate(self, removed, added):
        """Known groups after a local edit, keeping original indices for ordering."""
        override = {}
        for j in removed:
            pair = self.edges[j]
            if pair in override:
                continue
            # At most three incident positions are missing, so four suffice.
            k = next((p for p in self.positions[pair][:4] if p not in removed), None)
            override[pair] = (None if k is None else self.entry(
                k, pair, self.terms[k-2] if k>1 else BOS))
        for j, pair, before in added:
            old = override.get(pair, self.initial.get(pair))
            if old is None or j < old[0]:
                override[pair] = self.entry(j, pair, before)
        n,s = self.n,self.s
        for pair,new in override.items():
            previous = self.initial.get(pair)
            if previous is not None:
                n -= 1
                s -= previous[2]
            if new is not None:
                n += 1
                s += new[2]
        return n,s,override

    def displaced(self, candidates, override, last, before):
        """Largest loss in a later first occurrence if a hole hits its group."""
        loss = None
        for pair in candidates:
            entry = override.get(pair,self.initial[pair])
            if entry is not None and entry[0] > last and entry[1] and entry[1] != before:
                loss = entry[2] if loss is None else max(loss,entry[2])
        return loss

    def changes(self):
        terms, heads = self.terms,self.heads
        m = len(terms)
        for i in range(m+1):
            # Insertion is before i. Substitution and deletion consume i.
            for kind in (('ins','sub','del') if i<m else ('ins',)):
                k = i if kind=='ins' else i+1
                removed = tuple(j for j in range(i,k+2) if 0 < j < m)
                before = terms[i-1] if i>0 else BOS
                prev = terms[i-2] if i>1 else BOS
                added = []
                if k+1 < m:
                    # Pair is known; only the second left neighbour changes.
                    added.append((k+1,self.edges[k+1],before if kind=='del' else None))
                if kind=='del' and i>0 and k<m:
                    added.append((k,(terms[i-1],heads[k]),prev))
                n,s,override = self.recalculate(removed,added)
                if kind=='del':
                    yield kind,(n,s),0
                    continue
                count = int(i>0)+int(k<m)
                yield kind,(n,s),count
                losses = []
                if i>0:
                    losses.append(self.displaced(self.left.get(terms[i-1],()),override,k,prev))
                if k<m:
                    losses.append(self.displaced(self.right.get(heads[k],()),override,k,before))
                losses = [v for v in losses if v is not None]
                if losses:
                    yield kind,(n,s-max(losses)),count-1
                if len(losses)==2:
                    yield kind,(n,s-sum(losses)),count-2


class Reader(SplitReader):
    def table(self, text):
        terms = words(text)
        unique = {t:self.lexicon.path(t)[0] for t in dict.fromkeys(terms)}
        return Table(terms,[unique[t] for t in terms],self.common,self.value)
