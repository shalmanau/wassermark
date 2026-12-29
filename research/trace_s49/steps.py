"""Verify a whole S49 trajectory before exposing a single visible decision.

Only NumPy and the standard library are required. The order is the original
sampling order, including decisions for non-contiguous Fast slots.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PAD, START, END = 151643, 151644, 151645
LIMIT = {"ar4": 482, "ar": 320, "fast": 320}
TEMP = .75
TOP = 64
SUBBLOCK = 8


@dataclass(frozen=True)
class Step:
    slot: int
    forward: int
    ready: bool
    visible: bool
    prefix: list[int] | None
    options: list[int]
    prob: np.ndarray
    selected: int

    @property
    def token(self):
        return self.options[self.selected]


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _verify(data, item):
    model = item["model"]
    cap = LIMIT[model]
    raw = item["ids"]
    size = len(raw)
    n = item["decisions"]
    _require(type(n) is int and max(size, 1) <= n <= cap, "invalid decision count")
    _require(item["tokens"] == size and item["capped"] is (size == cap), "wrong output length")
    _require(all(type(t) is int and 0 <= t < PAD for t in raw), "invalid visible token")
    columns = {}
    kinds = dict(slot="iu", forward="iu", open="b", chosen="iu", ids="iu",
                 logits="f", confidence="f", top_mass="f")
    for name, kind in kinds.items():
        arr = np.asarray(data[name])
        shape = (n, TOP) if name in ("ids","logits") else (n,)
        _require(arr.shape == shape and arr.dtype.kind in kind, f"invalid {name} column")
        if kind == "f":
            _require(np.all(np.isfinite(arr)), f"nonfinite {name}")
        columns[name] = arr
    ids, values = columns["ids"], columns["logits"]
    _require(np.all((ids >= 0) & (ids <= END) & (ids != START)), "bad candidate token")
    _require(np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), "repeated candidate token")
    _require(np.all(values[:, 1:] <= values[:, :-1]), "candidate order")
    mass, confidence = columns["top_mass"], columns["confidence"]
    _require(np.all((confidence > 0.) & (confidence <= mass) & (mass <= 1.0001)),
             "invalid top-mass or confidence")
    rng = np.random.default_rng(item["seed"])
    out = []
    revealed = {}
    frontier, previous_step, previous_pos = 0, 0, -1
    for i in range(n):
        pos, f = int(columns["slot"][i]), int(columns["forward"][i])
        _require(0 <= pos < cap and pos not in revealed, "invalid slot or overwritten token")
        _require(1 <= f <= item["forwards"] and f >= previous_step, "forward order")
        if model != "fast":
            _require(f == i+1 and pos == i, "nonsequential AR")
        elif f == previous_step:
            base = item["prompt_tokens"]
            _require(previous_pos < pos and (base+pos)//SUBBLOCK == (base+previous_pos)//SUBBLOCK,
                     "Fast revelation order within one forward")
        else:
            _require(pos == frontier, "Fast must reveal first available slot")
        ready = bool(columns["open"][i])
        _require(ready == (pos == frontier), "prefix visibility mismatch")
        # Same transformation and RNG consumption as Recorder.step, including
        # the end token and decisions for Fast slots beyond the eventual end.
        weights = np.exp((values[i].astype(float)-float(values[i, 0]))/TEMP)
        p = weights/weights.sum()
        selected = min(int(np.searchsorted(np.cumsum(p), rng.random(), side="right")), TOP-1)
        token = int(ids[i, selected])
        _require(token == int(columns["chosen"][i]), "seed does not reproduce chosen token")
        if pos < size:
            _require(token == raw[pos], "different visible token")
        elif pos == size:
            _require(token in (PAD, END), "missing end token")
        revealed[pos] = token
        out.append(Step(pos, f, ready, pos < size, raw[:pos] if ready else None,
                        ids[i].tolist(), p, selected))
        while frontier in revealed and revealed[frontier] < PAD:
            frontier += 1
        if frontier in revealed:
            _require(i+1 == n, "decision after a visible end token")
        previous_step, previous_pos = f, pos
    _require(frontier == size and (size == cap or size in revealed), "gap or absent end token")
    if model != "fast":
        _require(item["forwards"] == n, "AR forward count")
    return out


def steps(data, item, *, include_tail=False):
    """Return an iterator after validating even the part it omits by default.

    data is an open S49 .npz (or a dictionary of its arrays) and item is a
    decoded JSONL record. A masked prefix is always None. For diagnostics,
    include_tail=True retains EOS and any previously sampled invisible slots.
    """
    try:
        records = _verify(data, item)
    except (KeyError, TypeError, IndexError, OverflowError) as err:
        raise ValueError("invalid or missing S49 field") from err
    return iter(records) if include_tail else (s for s in records if s.visible)
