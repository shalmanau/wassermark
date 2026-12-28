"""Checks of the exact green-list tail, key law and ordinary-word projection."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from research.diffusion.align import markllm_unigram
from research.prose_token.power import divergence, threshold, upper
from wassermark.prose_token import ProseToken, VOCAB, _hypergeom, _unigram


@pytest.mark.parametrize("seed", [17, 43, 101])
def test_unigram_ordinary_vocabulary(seed):
    assert np.array_equal(markllm_unigram(VOCAB, seed), _unigram(seed))


@pytest.mark.parametrize("n", [7, 8])
def test_hypergeom_includes_ties(n):
    masks = list(combinations(range(n), n//2))
    for u in range(1, n):
        hits = [sum(i < u for i in m) for m in masks]
        for k in set(hits):
            _, tail, best = _hypergeom(u, k, n)
            assert tail == pytest.approx(sum(h >= k for h in hits)/len(masks))
            assert best == pytest.approx(hits.count(max(hits))/len(masks))


def test_short_replies_and_power_limit():
    for alpha, n in ((.01, 7), (.001, 10)):
        assert threshold(n-1, alpha) == (None, 0.)
        k, fpr = threshold(n, alpha)
        assert k == n and 0 < fpr < alpha
        assert upper(alpha, 0.) == pytest.approx(alpha)
        assert upper(alpha, divergence(.8, alpha)) == pytest.approx(.8)
        assert upper(alpha, 100.) == 1.


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])


def synthetic(method):
    obj = ProseToken.__new__(ProseToken)
    obj.tok, obj.method, obj.words_only = Tokenizer(), method, True
    obj._weights = _unigram(123).astype(np.float32)
    obj.mapping = np.arange(VOCAB) % 4
    obj.basis = np.eye(4)
    obj._key = np.arange(4)
    return obj


@pytest.mark.parametrize("method", ["unigram", "h2"])
def test_only_words_carry_signal(method):
    tag = synthetic(method)
    answer = tag.detect("  ЛЁД: 100 % ... cold.\n\n ДА!")
    assert answer == tag.detect("лед COLD да")
    assert answer["valid"]
    assert tag.detect(" — 123!?")["pvalue"] == 1.
    assert not tag.detect("")["valid"]
    assert tag.detect("a a a") == tag.detect("A, A!   a.")
    with pytest.raises(TypeError):
        tag.detect(None)


def test_logit_callback_accepts_strided_memory_but_never_specials():
    data = np.zeros((VOCAB+3, 3), dtype=np.float32)
    tag = synthetic("unigram")
    tag.llama_processor(.65, 1.35)(np.zeros(1, dtype=int), data[:, 1])
    assert np.allclose(data[:VOCAB, 1], tag._weights*(.65*1.35))
    assert not np.any(data[VOCAB:]) and not np.any(data[:, [0, 2]])
    for temp, strength in ((0., 1.), (.5, float("nan")), (.65, -1.)):
        with pytest.raises(ValueError):
            tag.shift_numpy(temp, strength)
