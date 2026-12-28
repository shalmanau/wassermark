"""P8d on six saved visible Fast-dLLM trajectories with real adaptive temperature."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.availability import Document, categorical
from research.prose_race.context import AddressBook, METHODS
from research.prose_race.context_pilot import EDITS, STATS, Frozen, fresh_trial
from research.prose_token.fit import TOKENIZER
from wassermark.prose_token import VOCAB

DRAWS = 128


class Adaptive(Document):
    def distribution(self, *args):
        return softmax(self.raw/self.temp[:, None], axis=1)


def frozen_visible(path, raw):
    with np.load(path, allow_pickle=False) as archive:
        steps = archive['step']
        ids = archive['ids'].astype(np.int64)
        logits = archive['logits'].astype(np.float64)
        ready, temp = archive['ready'], archive['temperature']
        confidence = archive['confidence'].astype(np.float64)
    expected_temp = np.where(ready, .5+.4*np.clip((.9-confidence)/.35, 0., 1.), .5)
    n = raw['n_tokens']
    if (ids.shape != (n, 64) or logits.shape != ids.shape or np.any(ids < 0)
            or np.any(ids > VOCAB+2) or np.any(np.diff(logits, axis=1) > 0)
            or np.any(steps < 1) or np.any(steps > raw['calls'])
            or not np.isfinite(logits).all() or not np.isfinite(temp).all()
            or np.any(confidence < 0) or np.any(confidence > 1)
            or not np.array_equal(ready, steps == np.maximum.accumulate(steps))
            or not np.allclose(temp, expected_temp, rtol=0, atol=1e-12)
            or np.count_nonzero(ready) != raw['active']
            or not np.isclose(confidence.sum(), raw['sum_confidence'])
            or not np.isclose(temp.sum(), raw['sum_temperature'])):
        raise ValueError(f'Bad archive {path.name}')
    logits[ids >= VOCAB] = -np.inf
    if not np.all(np.isfinite(logits).any(axis=1)):
        raise ValueError('No ordinary token')
    doc = Adaptive(str(raw['index']), ids, logits, steps)
    doc.temp = temp
    return doc


def describe(points):
    stats = dict(zip(STATS, points.mean((0, 1)).tolist(), strict=True))
    stats['read_by_prompt'] = points[:, :, 0].mean(1).tolist()
    stats['binary_by_prompt'] = points[:, :, STATS.index('binary')].mean(1).tolist()
    return stats


def evaluate(root, tokenizer, corpus):
    start = time.process_time()
    if digest(tokenizer) != TOKENIZER:
        raise ValueError('Wrong tokenizer')
    tok = Tokenizer.from_file(str(tokenizer))
    book = AddressBook.load(tok, corpus)
    reference = json.loads(Path(__file__).with_name('fast_raw.json').read_text())
    rows, summary = [], []
    rng = np.random.default_rng(74821)
    field = np.random.default_rng(74822)
    for row in reference['rows']:
        path = root/f"{row['index']:02}-raw.npz"
        doc = frozen_visible(path, row)
        frozen = Frozen(doc, tok)
        picks = categorical(frozen.p, rng.random((DRAWS, len(doc.ids))))
        trials = []
        for j in range(DRAWS):
            seed = int(rng.integers(2**62))
            trial, _ = fresh_trial(book, [frozen], [picks[j]], seed, j % 2, field)
            trials.append([trial[k] for k in METHODS])
        rows.append(trials)
        summary.append(dict(index=row['index'], n=row['n_tokens'], ready=int(doc.allowed.sum()),
                            sha256=digest(path)))
        print(path.name, round(time.process_time()-start, 3), flush=True)
    values = np.asarray(rows, dtype=float)
    results = {}
    for i, method in enumerate(METHODS):
        output = {}
        original = values[:, :, i, 0, 0] > 0
        for j, view in enumerate(EDITS):
            data = values[:, :, i, j]
            stats = describe(data)
            stats['conditional'] = float(data[original, 0].mean()) if original.any() else None
            if view == 'replace':
                changed = data[:, :, STATS.index('length_changed')] > 0
                for flag in (True, False):
                    subset = data[changed == flag]
                    stats['different' if flag else 'same'] = dict(n=len(subset), **{
                        col: float(subset[:, STATS.index(col)].mean()) if len(subset) else None
                        for col in ('read', 'binary', 'presence', 'retained')})
            output[view] = stats
        results[method] = output
    deltas = {v: results['count1'][v]['binary']-results['position'][v]['binary'] for v in EDITS}
    passed = deltas['original'] >= -.05 and deltas['replace'] >= .05 and deltas['delete'] >= .1
    return dict(passed=passed, binary_delta=deltas, trials=DRAWS, traces=summary, methods=results,
                tokenizer_sha256=TOKENIZER, corpus_sha256=digest(corpus),
                cpu_seconds=time.process_time()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'tokenizer', 'corpus', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.trace, args.tokenizer, args.corpus),
                                   indent=2, allow_nan=False)+'\n')
