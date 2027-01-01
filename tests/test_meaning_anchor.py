from random import Random
import pytest
from wassermark.meaning_anchor import Anchored, _layers, _corrections, decode
from wassermark.meaning_text import Edit, _pieces, apply


@pytest.mark.parametrize("b,m", [(2, 3), (3, 3), (5, 5), (5, 6), (6, 7)])
def test_complete_address_table_and_replacement(b, m):
    layer = _layers(b, m, False)
    assert len(_corrections(layer)) == 1 + ((1 << b) - 1) * (1 << m)
    for i in range(layer.n):
        for j in range(1 << b):
            r = decode(layer, layer.column(i, j) ^ (1029 << layer.r))
            assert r.data == 1029


@pytest.mark.parametrize("sparse", [True, False])
def test_anchor_composition_and_reorder(sparse):
    t = "Вместе с ними приехало несколько гостей. Летом человек поехал в новый дом. Вечером было очень тепло."
    p = _pieces(t)
    profile = Anchored(p, 5, 6, sparse=sparse)
    bank = []
    for i, w in enumerate(p.tokens):
        for alt in ("также", "пример", "на самом деле"):
            if w != alt:
                bank.append(Edit(p.starts[i], p.ends[i], alt))
    edges, variants = profile.columns(bank, 64)
    rng = Random(196)
    for _ in range(120):
        mask = []
        for i in rng.sample(range(len(edges)), min(12, len(edges))):
            if all(
                edges[i].start >= edges[j].end or edges[j].start >= edges[i].end
                for j in mask
            ):
                mask.append(i)
        value = profile.value()
        for i in mask:
            value ^= edges[i].delta
        final = apply(t, [variants[i] for i in mask])
        actual = Anchored(_pieces(final), 5, 6, sparse=sparse)
        assert not (value ^ actual.value()) & ((1 << 64) - 1)
        permuted = ". ".join(reversed(final.strip(".").split(". ")))
        assert (
            actual.value() == Anchored(_pieces(permuted), 5, 6, sparse=sparse).value()
        )


def test_arbitrary_replacement_list_contains_the_right_message():
    pr = Anchored(
        _pieces("Длинная первая фраза. Пишем ещё. Теперь и третья фраза."), 3, 3
    )
    layer = pr.layer
    target = 0x9ABCDEF
    for old in (layer.column(i, j) for i in range(8) for j in range(8)):
        for observed in pr.terms:
            pr.total = (target << layer.r) ^ old ^ observed
            assert target in {r.data for r in pr.readings(0, retry=True)}
