"""Blind semantic extraction. No access to author text fragments or prompt IDs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np


WORDS = re.compile(r'[^\W_]+')
LENGTHS = (6, 12, 18)
CHECKSUM = '267ffef4f58217df1109139593a5c02fc74185697fc347a4a6a555055603509f'


def canonical(text):
    return ' '.join(WORDS.findall(text.lower()))


def windows(text):
    items = canonical(text).split()
    if not items:
        return []
    parts = []
    for size in LENGTHS:
        end = max(0, len(items)-size)
        for start in list(range(0, end+1, size//2))+[end]:
            parts.append(' '.join(items[start:start+size]))
    return list(dict.fromkeys(parts))


def vocab():
    raw = Path(__file__).with_name('roles.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError('public role descriptions changed')
    roles = json.loads(raw)
    if len(roles) != 10 or any(len(row) != 11 for row in roles.values()):
        raise ValueError('wrong public dimensions')
    return list(roles), [canonical(s) for row in roles.values() for s in row]


def evidence(similarity):
    value = np.asarray(similarity, dtype=float)
    if value.ndim != 2 or value.shape[1] != 110 or not value.shape[0] or not np.isfinite(value).all():
        raise ValueError('need finite similarities per window and anchor')
    value = value.reshape(len(value), 10, 11)
    return (value-.5*value.mean(axis=2, keepdims=True)).max(axis=0)


class Evidence:
    def __init__(self, encoder):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.names, proto = vocab()
        self.encoder = encoder
        self.vectors = np.stack([encoder.encode(p) for p in proto]).astype(float)
        self.tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), lowercase=False)
        self.lexicon = self.tfidf.fit_transform(proto)

    def read(self, text):
        start = time.process_time()
        parts = windows(text)
        if not parts:
            return dict(valid=False, semantic=np.zeros((10, 11)), lex=np.zeros((10, 11)),
                        warm_ms=0., windows=0)
        x = np.stack([self.encoder.encode(p) for p in parts]).astype(float)
        scores = evidence(x@self.vectors.T)
        warm_ms = (time.process_time()-start)*1.e3
        lexical = evidence((self.tfidf.transform(parts)@self.lexicon.T).toarray())
        return dict(valid=True, semantic=scores, lex=lexical, warm_ms=warm_ms, windows=len(parts))


def costs(scores, *, hard=False):
    x = np.asarray(scores, dtype=float)
    if x.shape != (10, 11) or not np.isfinite(x).all():
        raise ValueError('invalid role score matrix')
    if hard:
        return (np.arange(11)[None, :] != x.argmax(axis=1)[:, None]).astype(np.int64)
    return np.rint(100.*(x.max(axis=1, keepdims=True)-x)).astype(np.int64)
