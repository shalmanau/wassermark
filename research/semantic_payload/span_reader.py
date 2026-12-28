"""Text-only reader. No quote boundaries, original request, answer frame or sent plan."""
from __future__ import annotations

import time

import numpy as np

from .aliases import fast_board
from .reader import canonical, costs, evidence
from .span_model import probabilities, free, posterior, quantize


LENGTHS = (3, 6, 9, 12, 18)
FAST = (6, 12)
BASE = (6, 12, 18)
METHODS = ('Span', 'Free', 'Fast', 'Max', 'Lex')


def make_windows(text):
    words = canonical(text).split()
    if not words:
        return [], [], []
    spans, records, factors = [], [], []
    for length in LENGTHS:
        last = max(0, len(words)-length)
        starts = sorted(set(range(0, last+1, length//2)) | {last})
        for i in starts:
            spans.append((i, min(len(words), i+length)))
            records.append(' '.join(words[i:i+length]))
            factors.append((length, 1./len(starts)))
    return np.asarray(spans), records, np.asarray(factors)


def normalized_rows(x):
    length = np.linalg.norm(x, axis=1)
    if not (length > 0).all():
        raise ValueError('empty prototype')
    return x/length[:, None]


class SpanReader:
    def __init__(self, encoder, train):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.encoder = encoder
        source = [canonical(s) for s in np.ravel(train)]
        x = self.embed(source).reshape(110, 16, -1)
        self.centers = normalized_rows(x.mean(axis=1))
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,5), lowercase=False)
        z = self.vectorizer.fit_transform(source)
        lexicon = np.stack([np.asarray(z[i*16:(i+1)*16].mean(axis=0)).ravel() for i in range(110)])
        self.lexicon = normalized_rows(lexicon)

    def embed(self, texts):
        return np.stack([self.encoder.encode(text) for text in texts]).astype(float)

    def singles(self, val):
        x = self.embed([canonical(s) for s in np.ravel(val)]).reshape(10,11,2,-1)
        similarity = np.einsum('iabd,icd->iabc', x, self.centers.reshape(10,11,-1))
        hit = similarity.argmax(axis=-1) == np.arange(11)[None, :, None]
        return dict(total=int(hit.size), correct=int(hit.sum()), by_role=hit.sum(axis=(1,2)).tolist())

    def read(self, text):
        start = time.process_time()
        spans, records, info = make_windows(text)
        if not records:
            return dict.fromkeys(METHODS), {'valid': False}
        base = np.isin(info[:, 0], BASE)
        cache = {}
        # Compute Fast first. Charge each required encoder call to both Fast and Span.
        fast = np.isin(info[:, 0], FAST)
        for i in np.flatnonzero(fast):
            s = records[i]
            if s not in cache:
                cache[s] = self.encoder.encode(s)
        x = np.stack([cache[records[i]] for i in np.flatnonzero(fast)]).astype(float)
        sim = (x@self.centers.T).reshape(len(x), 10, 11)
        pre = time.process_time()
        w, r = probabilities(sim, info[fast, 1])
        quick = fast_board(quantize(free(w, r)))
        fast_end = time.process_time()
        for s in records:
            if s not in cache:
                cache[s] = self.encoder.encode(s)
        x = np.stack([cache[s] for s in records]).astype(float)
        sim = x@self.centers.T
        w, r = probabilities(sim.reshape(len(x),10,11), info[:, 1])
        pre_dp = time.process_time()
        marg = posterior(spans, w, r)
        after_dp = time.process_time()
        full = fast_board(quantize(marg.symbols)) if marg is not None else None
        full_end = time.process_time()
        detached = fast_board(quantize(free(w, r)))
        det_end = time.process_time()
        maximum = fast_board(costs(evidence(sim[base])))
        z = self.vectorizer.transform([records[i] for i in np.flatnonzero(base)])
        lexical = fast_board(costs(evidence(z@self.lexicon.T)))
        end = time.process_time()
        timing = dict(valid=marg is not None, windows=len(records), distinct=len(cache),
                      fast_windows=int(fast.sum()), fast_s=fast_end-start,
                      full_s=(pre-start)+(full_end-fast_end),
                      free_s=(pre-start)+(pre_dp-fast_end)+(det_end-full_end),
                      dp_s=after_dp-pre_dp, total_s=end-start)
        if marg is not None:
            timing.update(z=marg.mass, tc=marg.tc, entropy=marg.entropy_cap,
                          bound=marg.bound())
        return dict(Span=full, Free=detached, Fast=quick, Max=maximum, Lex=lexical), timing
