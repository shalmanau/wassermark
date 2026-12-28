"""Common-support CertMark and the ordinary-word adaptations in PLAN.md."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaincc

from research.certmark import upstream as cm
from wassermark.local_race import LocalRace, VOCAB
from wassermark.projected_race import weighted_choice
from wassermark.projector import QwenProjector
from wassermark.walsh_clock import Decoding
from wassermark.wordcode import MIN_WORDS, lexical_text

H = 3
WIDTHS = (8, 16)
SHA256 = 'f8a7520c63c30f3c6d826a26269c825d5236ca9753c30f0ed4c7c50f51ffa930'


def check_source():
    notice = json.loads(Path(__file__).with_name('NOTICE.json').read_text())
    actual = hashlib.sha256(Path(cm.__file__).read_bytes()).hexdigest()
    if not actual == notice['sha256'] == SHA256 or not notice['license'].startswith('MIT License'):
        raise ValueError('Different CertMark source or missing license')
    return actual


def domain(key, bits):
    if bits not in WIDTHS:
        raise ValueError('unsupported width')
    return int(np.random.default_rng([55631, bits, key]).integers(1 << 31))


def events(ids, *, count=False):
    """First occurrence of each h-gram. Count is an ablation, not the original decoder."""
    if count:
        yield from zip(LocalRace.addresses(ids), ids, strict=True)
        return
    seen = set()
    for j in range(H, len(ids)):
        ctx = tuple(int(t) for t in ids[j-H:j])
        if ctx not in seen:
            seen.add(ctx)
            yield ctx, int(ids[j])


class Writer:
    """Single chunk. The caller presents only the model's actual top-k support."""

    def __init__(self, tok, mode, key, bits, message, rng, prompt, *, synthetic_tail=False):
        if mode not in ('raw', 'words', 'count') or bits not in WIDTHS:
            raise ValueError('unknown mode or width')
        if not 0 <= message < (1 << bits) or cm.chunking(bits,16) != (bits,1):
            raise ValueError('single valid chunk required')
        self.key, self.message, self.rng = key, message, rng
        self.tok, self.mode = tok, mode
        canonical = mode != 'raw' and not synthetic_tail
        prompt_ids = self.ids(tok.decode(prompt, skip_special_tokens=False)) if canonical else prompt
        self.tail = list(prompt_ids[-H:])
        self.project = QwenProjector(self) if mode != 'raw' else None
        self.raced = {}
        self.repeated = self.skipped = self.single = self.off_prefix = 0

    def ids(self, text):
        return self.tok.encode(lexical_text(text), add_special_tokens=False).ids

    def address(self, prefix):
        if self.mode == 'count':
            return LocalRace.address(prefix)
        return tuple((self.tail+list(prefix[-H:]))[-H:])

    def winner(self, addr, pos, candidates, masses):
        s = cm.ctx_seed(self.key, addr)
        repeat = addr in self.raced
        seed = cm.fresh_seed(s, pos) if repeat else cm.msg_seed(s, self.message)
        u = cm.uniforms(seed, np.asarray(candidates))
        if not ((u > 0) & (u < 1)).all():
            raise FloatingPointError('draw outside the open interval')
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.where(masses > 0, np.log(u)/masses, -np.inf)
        # Match the full-vocabulary numpy argmax even at exact ties.
        top = int(np.argmax(v))
        best = int(candidates[top])
        if (v == v[top]).sum() > 1:
            best = min(c for c, t in zip(candidates, v, strict=True) if t == v[top])
        if repeat:
            self.repeated += 1
        else:
            self.raced[addr] = int(best)
        return int(best)

    def draw(self, probability, ids, prefix):
        p = np.asarray(probability, dtype=float)
        if any(t >= VOCAB for t in prefix):
            self.off_prefix += 1
            return int(ids[weighted_choice(p, self.rng)])
        if self.mode == 'raw':
            return self.winner(self.address(prefix), len(prefix), ids, p)
        addr, visible = self.project(prefix, ids)
        probe = weighted_choice(p, self.rng)
        if visible[probe] is None:
            self.skipped += 1
            return int(ids[probe])
        groups = {}
        for j, code in enumerate(visible):
            if code is not None and p[j] > 0:
                groups.setdefault(code, []).append(j)
        self.single += int(len(groups) == 1)
        masses = np.array([sum(p[i] for i in g) for g in groups.values()])
        chosen = self.winner(addr, len(prefix), list(groups), masses)
        idx = groups[chosen]
        i = idx[0] if len(idx) == 1 else idx[weighted_choice(p[idx], self.rng)]
        return int(ids[i])

    def matches(self, ids):
        return sum(self.raced.get(c) == t for c,t in events(ids, count=self.mode == 'count'))


@dataclass(frozen=True)
class Result:
    decision: Decoding
    certificate: float


def summarize(score, n, word_count):
    """Authors' K-1 wrong-number bound and K-member null family for detection."""
    if not np.isfinite(score).all():
        raise FloatingPointError('non-finite scores')
    i = int(score.argmax())
    tied = int(np.count_nonzero(score == score[i]))
    tail = float(gammaincc(n,score[i])) if n else 1.
    p = min(1., len(score)*tail) if word_count >= MIN_WORDS else 1.
    return Result(Decoding(i,p,tied,n,n), min(1.,(len(score)-1)*tail))


class Reader:
    """Precompute the constant message-dependent term from upstream.msg_seed.

    No prompt, generation state or sender's message. An optional per-answer
    cache for repeated edit tests stores only vectors from that same key.
    """

    def __init__(self, key, bits, *, count=False):
        if bits not in WIDTHS:
            raise ValueError('unsupported width')
        self.key, self.bits, self.count = key, bits, count
        cand = np.arange(1 << bits, dtype=np.uint64)
        self.m = cm._mix((cand+np.uint64(1))*cm._G2 ^ cm._SALT_MSG)

    def upstream(self, ids):
        if self.count:
            raise ValueError('not the h-gram version')
        detector = cm.CertMarkDetector(None, self.bits, self.key, h=H, chunk_bits=16)
        score, n = detector.scores_ids([ids])
        return score[0], int(n[0])

    def scores(self, ids, *, cache=None):
        score = np.zeros(len(self.m), dtype=np.float64)
        n = 0
        for c, t in events(ids, count=self.count):
            value = None if cache is None else cache.get((c,t))
            if value is None:
                seed = cm._mix(cm.ctx_seed(self.key, c) ^ self.m)
                value = -np.log1p(-cm.uniforms(seed,t))
                if cache is not None:
                    cache[c,t] = value
            score += value
            n += 1
        return score, n

    def evaluate(self, ids, word_count, *, cache=None, verify=False):
        score, n = self.scores(ids, cache=cache)
        if verify:
            ref, count = self.upstream(ids)
            if n != count or not np.array_equal(ref, score):
                raise AssertionError('author and optimized model-agnostic scores differ')
        return summarize(score,n,word_count)
