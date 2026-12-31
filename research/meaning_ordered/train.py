"""Fit symmetric conditional-logit order preferences to four UD train parts."""

import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from research.meaning_linearize.train import TRAIN, trees

from .order import features, windows


def run(root, output):
    # Reuse feature names to make the training dump fit on small machines.
    matrix = []
    pool = {}
    count = Counter()
    for source in TRAIN:
        for t in trees(root, source):
            for h, row, k in windows(t):
                x = {pool.setdefault(s, s): v for s, v in features(t, h, row, k).items()}
                if x:
                    matrix.append(x)
                    count.update(x.keys())
        print(source, len(matrix), len(pool), round(time.process_time(), 2), flush=True)
    vocab = DictVectorizer()
    F = vocab.fit_transform({f: v for f, v in x.items() if count[f] >= 7} for x in matrix)
    del matrix
    print(F.shape, F.nnz, flush=True)
    ids = np.random.default_rng(163).permutation(F.shape[0])

    def fit(A):
        X = sparse.vstack([A, -A])
        y = np.r_[np.ones(A.shape[0]), np.zeros(A.shape[0])]
        reg = LogisticRegression(
            C=0.12, max_iter=400, fit_intercept=False, tol=2e-6, solver="liblinear"
        )
        reg.fit(X, y)
        return reg

    model = fit(F[ids[8000:]])
    z = model.decision_function(F[ids[:8000]])
    print("diagnostic", np.mean(z > 0), np.mean(abs(z) < 1.1), flush=True)
    reg = fit(F)
    weights = {
        k: round(float(w), 6)
        for k, w in zip(vocab.get_feature_names_out(), reg.coef_[0])
        if abs(w) > 0.0005
    }
    output.write_bytes(
        gzip.compress(
            json.dumps(weights, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    print("total", len(weights), output.stat().st_size, round(time.process_time(), 3))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
