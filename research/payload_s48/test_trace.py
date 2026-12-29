"""Model-free checks of the common trace replay and the conditional clock law."""
from types import SimpleNamespace
import math

import numpy as np
import pytest

from research.trace_s49.steps import END, steps
from .code import index
from .race import Chance, Sampler
from .trace import Posterior


def fake_trace(model="fast"):
    # Fast commits token 4 before the end at 2 has been revealed. The gap at 3
    # never gets filled. A sequential AR trace has no such invisible token.
    fast = model == "fast"
    slot = [0, 4, 1, 2] if fast else [0, 1, 2]
    selected = [91, 123, 94, END] if fast else [91, 94, END]
    f = [2, 2, 3, 3] if fast else [1, 2, 3]
    n = len(slot)
    data = dict(slot=np.array(slot), chosen=np.array(selected), forward=np.array(f),
                open=np.array([i != 4 for i in slot]),
                ids=np.array([[x, *range(63)] for x in selected]),
                logits=np.tile([0., *([-35.]*63)], (n, 1)),
                confidence=np.ones(n), top_mass=np.ones(n))
    meta = dict(model=model, ids=[91,94], capped=False, tokens=2, seed=4,
                forwards=3, prompt_tokens=16, decisions=n)
    return data, meta


@pytest.mark.parametrize("model", ["ar4", "ar", "fast"])
def test_visible_prefix_and_hidden_suffix(model):
    data, meta = fake_trace(model)
    visible = list(steps(data, meta))
    assert [(s.token, s.slot, s.prefix) for s in visible] == [(91, 0, []), (94, 1, [91])]
    full = list(steps(data, meta, include_tail=True))
    assert full[-1].token == END and not full[-1].visible
    if model == "fast":
        assert full[1].token == 123 and full[1].prefix is None and not full[1].ready


@pytest.mark.parametrize(("field", "i", "v"), [
    ("slot", 1, 0), ("open", 1, True), ("chosen", 1, 17), ("chosen", 3, END-2),
    ("forward", 1, 1), ("forward", 1, 3), ("slot", 3, 3), ("slot", 0, 2),
    ("confidence", 2, np.nan), ("ids", (3, 2), 0)])
def test_bad_row_raises_before_iteration(field, i, v):
    data, meta = fake_trace()
    data[field][i] = v
    with pytest.raises(ValueError):
        steps(data, meta)


def test_absent_end_and_unrevealed_start_are_rejected():
    data, meta = fake_trace()
    with pytest.raises(ValueError):
        steps({k:v[:-1] for k,v in data.items()}, dict(meta, decisions=3))
    with pytest.raises(ValueError):
        steps(data, dict(meta, ids=[0, 94]))


class Tiny:
    def encode(self, s, **_):
        return SimpleNamespace(ids=[ord(c) for c in s], tokens=list(s))

    def id_to_token(self, i):
        return chr(i)

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize("mode", ["C", "T", "G"])
def test_losing_first_head_then_reoffering_it(mode):
    # A and a have the same head. C censored at log(2), then a direct race.
    # Condition on comma first, then a. Both the path probability and the
    # conditional distribution on that path are known independently.
    tok = Tiny()
    rng = np.random.default_rng(128)
    s = Sampler(tok, 0, 8, 93, rng, mode)
    first, second = [65, 97, 98, 44], [97, 98]
    p1, p2 = np.array([.15, .10, .25, .5]), np.array([.75, .25])
    q2 = Chance.make(second, p2, tilted=mode=="T").mass[97]
    shift = math.log(2)/2 if mode != "G" else 0.
    post = Posterior(tok, "a")
    post.visit(s.projection([], first), p1, 3)
    post.visit(s.projection([44], second), p2, 0)
    tape = post.tapes[mode]
    assert tape.elapsed[0] == pytest.approx(shift) and tape.rate[0] == pytest.approx(q2)
    assert not tape.lost[0] and tape.event[0] == 1.
    observed = []
    for seed in range(6000):
        trial = Sampler(tok, seed, 8, 93, rng, mode)
        if trial.draw(p1, first, []) != 44 or trial.draw(p2, second, [44]) != 97:
            continue
        observed.append(trial.field.time(0, 97, index(8, 93)))
    assert abs(len(observed)/6000 - q2/2) < .024
    sample = (np.sort(observed)-shift)/q2
    assert sample.min() >= 0.
    assert np.max(np.abs(1-np.exp(-sample)-np.arange(len(sample))/len(sample))) < .05


def test_tempering_limits():
    rng = np.random.default_rng(93)
    for _ in range(100):
        p = rng.dirichlet(np.full(20, .15))
        active = [*range(19), None]
        c = Chance.make(active, p, tilted=True)
        assert c.price <= .02
        assert np.all(np.array(list(c.mass.values())) <= 3.0000001*p[:-1]/p[:-1].sum())
        assert c.total == pytest.approx(1.-p[-1])
