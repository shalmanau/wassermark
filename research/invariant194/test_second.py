"""Public Contrast profile and the slower training implementation must agree."""

from __future__ import annotations

import json
from hashlib import sha256
from importlib.resources import files
from itertools import product
from random import Random

import pytest

from research.invariant194.boost import Boost
from research.invariant194.certificate import compact
from wassermark.meaning_contrast import _EXTRA, Contrast, _edge, _node
from wassermark.meaning_invariant import Invariant
from wassermark.meaning_text import Edit, _pieces, apply


def test_frozen_table():
    raw = files("wassermark").joinpath("meaning_contrast.json").read_bytes()
    assert (
        sha256(raw).hexdigest()
        == "7af1e25913feb7c4d9ab05185d6f7441eaca36b7dffca232b3d6d0a89fcd8945"
    )
    assert len(json.loads(raw)) == len(_EXTRA) == 58
    assert {q[0] for q in _EXTRA} <= set("FHKSULRPQW")


def test_fixed_vocabulary_layer_matches_generic_learner():
    tokens = {"", "a", "20", "и", "с", "от", "три", "много", "очень", "требуется", "снова", "ящик"}
    for cond in _EXTRA:
        word = cond[1:]
        if cond[0] in "FHKSU":
            word = (word + "ов") if cond[0] == "F" else ("при" + word)
        if cond[0] in "PQ":
            word = word[1:]
        tokens.add(word)
    p = _pieces("Мой текст.")
    new = Contrast(p)
    ref = Boost(p, _EXTRA)
    ref.key = new.key
    for a, b in product(tokens, repeat=2):
        assert new._links(a, (), b) == ref._links(a, (), b)
    assert _node("называть") and _node("примерно")
    assert _edge("сведения", "вновь") and _edge("января", "много")


def test_extra_gate_can_disambiguate_order_and_custom_keys_change_reading():
    p = _pieces("Ученик сад розы.")
    base = Invariant(p)
    extra = Contrast(p)
    a = ("", ("хранились", "постепенно", "вновь"), "")
    b = ("", ("постепенно", "хранились", "вновь"), "")
    assert extra._links(*a) != extra._links(*b)
    assert base.key != extra.key
    assert extra.value() != Contrast(p, key=b"different").value()


def test_incremental_delta_equals_blind_readout():
    text = "На севере вновь наступило лето. К январю появилось много снега. Однако он растаял."
    p = _pieces(text)
    q = Contrast(p)
    for i, (a, b) in enumerate(zip(p.starts, p.ends)):
        for t in (
            "согласно",
            "год",
            "снова",
            "называли",
            "вновь",
            "прежде всего",
            "согласно новой версии",
        ):
            if t == p.tokens[i]:
                continue
            e = Edit(a, b, t)
            _, _, delta = q.delta(e)
            new = Contrast(_pieces(apply(text, [e])))
            assert q.value() ^ delta == new.value()
            assert len(list(new.symbols(4))) == p.n
    with pytest.raises(NotImplementedError):
        q.read()


def test_certified_single_deletions_are_exhaustive():
    rng = Random(195)
    for _ in range(10):
        group1 = " ".join(
            rng.choices(["три", "раза", "вновь", "рассказали", "ему", "примерно"], k=7)
        )
        text = "Зима. " + group1 + ". Следующая остановка."
        p = _pieces(text)
        ref = Contrast(p).value() & ((1 << 44) - 1)
        truth = sum(
            (Contrast(_pieces(text[:a] + text[b:])).value() & ((1 << 44) - 1)) == ref
            for a, b in zip(p.starts, p.ends)
        )
        assert compact(text, 1, 44, Contrast).counts[1] == truth
