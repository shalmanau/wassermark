"""B4. Word/BPE row assignment and blind one-word scan on precomputed fields."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

import numpy as np
from scipy.special import gammaincc

from wassermark.exp_scan import contributions, grid, peak_sums, scan_sf
from wassermark.local_race import LocalRace
from wassermark.wordcode import MIN_WORDS, lexical_text

BOS = (-1, 0)


def current_rows(ids, starts):
    """Word and offset of each BPE. Qwen uses Ġ at the start of spaced words."""
    out = []
    word, offset = 0, 0
    for i, t in enumerate(ids):
        if i and t in starts:
            word, offset = word+1, 0
        out.append((word, offset))
        offset += 1
    return out


def checked_ids(text, tokenizer, starts):
    """Check that the integer addresses agree with tokenizing separate words."""
    tokens = text.split()
    parts = [tokenizer.encode((' ' if i else '')+word, add_special_tokens=False).ids
             for i, word in enumerate(tokens)]
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    truth = [(i, j) for i, part in enumerate(parts) for j in range(len(part))]
    if ids != [v for part in parts for v in part] or current_rows(ids, starts) != truth:
        raise ValueError('canonical cross-word segmentation changed')
    return ids


def next_address(past, starts, winner, previous):
    if not past:
        return BOS if previous else (0, 0)
    prefix = current_rows(past, starts)
    w, j = prefix[-1]
    if previous:
        return w, j
    return (w+1, 0) if winner in starts else (w, j+1)


@dataclass
class Tape:
    base: list
    plus: list
    minus: list
    bounds: np.ndarray


def tape(ids, starts, n_words, previous):
    """Address groups. The separate BOS in B4p is fixed across all hypotheses."""
    if not ids or n_words < 1:
        raise ValueError('expected a nonempty canonical input')
    rows = current_rows(ids, starts)
    if rows[-1][0] != n_words-1:
        raise ValueError('boundary count mismatch')
    addresses = [BOS]+rows[:-1] if previous else rows
    cells = list(zip(addresses, ids, strict=True))
    fixed = int(previous)
    lengths = np.bincount([a[0] for a in addresses[fixed:]], minlength=n_words)
    bounds = np.r_[fixed, fixed+np.cumsum(lengths)]
    plus = [((w+1, j), t) for (w, j), t in cells[fixed:]]
    minus = [((w-1, j), t) for (w, j), t in cells[bounds[1]:]]
    return Tape(cells, plus, minus, bounds)


def prefix(values):
    totals = np.cumsum(values, axis=-1, dtype=float)
    return np.concatenate([np.zeros((*totals.shape[:-1], 1)), totals], axis=-1)


def peaks(t, a, up, down):
    """Exact maxima over the original hypotheses, no artificial padding."""
    n = len(t.base)
    b = t.bounds
    left = prefix(a)[..., b]
    right_up = prefix(up[..., ::-1])[..., n-b]
    right_down = prefix(down[..., ::-1])[..., n-b[1:]]
    return np.max(left+right_up, axis=-1), np.max(left[..., :-1]+right_down, axis=-1)


def direct(x):
    """One raw tail per direction, before correction for testing both signs."""
    return gammaincc(x.shape[-1], np.sum(x, axis=-1))


def word_scores(t, field):
    a = field(t.base)
    base = direct(a)
    up, down = peaks(t, a, field(t.plus), field(t.minus))
    n = len(t.base)
    m = n-int(np.diff(t.bounds).min())
    if not m:
        return base, np.minimum(2.*base, 4.*scan_sf(n, up))
    return base, np.minimum.reduce((2.*base, 4.*scan_sf(n, up), 4.*scan_sf(m, down)))


def position_scores(ids, field):
    """Same correction as the B1a detector. Fields can be exact real Exp draws."""
    n = len(ids)
    a = field(list(enumerate(ids)))
    base = direct(a)
    joint = np.ones_like(base)
    for d, weight in grid(6):
        if not d:
            joint = np.minimum(joint, base/weight)
            continue
        m = n+min(d, 0)
        if m > 0:
            b = field([(i+max(d, 0), ids[i-min(d, 0)]) for i in range(m)])
            joint = np.minimum(joint, scan_sf(m, peak_sums(a[..., :m], b))/weight)
    return base, joint


def local_scores(ids, field):
    return direct(field(list(zip(LocalRace.addresses(ids), ids, strict=True))))


def decision(tails, n_words):
    if n_words < MIN_WORDS:
        return None, 1.
    return int(np.argmin(tails)), min(1., 2.*float(np.min(tails)))


def read_public(text, tokenizer, starts, key, previous=False, scan=True):
    """CPU benchmark using an actual deterministic B4 table, not a replay."""
    normalized = lexical_text(text)
    count = len(normalized.split())
    if count < MIN_WORDS:
        return None, 1.
    ids = tokenizer.encode(normalized, add_special_tokens=False).ids
    rows = tape(ids, starts, count, previous)

    def field(cells):
        uniforms = []
        for (w, j), token in cells:
            address = struct.pack('<iII', w, j, token)
            raw = hashlib.blake2b(address, key=key, person=b'wm.b4p' if previous else b'wm.b4c',
                                  digest_size=8).digest()
            uniforms.append(((int.from_bytes(raw, 'little') >> 12)+.5)*2.**-52)
        return contributions(uniforms)

    tails = word_scores(rows, field)[1] if scan else direct(field(rows.base))
    return decision(tails, count)
