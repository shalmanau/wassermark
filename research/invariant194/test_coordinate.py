"""Equivalent gate compilation, incremental changes, and independent keys."""

from __future__ import annotations

from itertools import product

from research.invariant194.coordinate import Coordinate
from research.invariant194.shape import Geometry
from wassermark.meaning_contrast import Contrast
from wassermark.meaning_text import Edit, _pieces, apply


def test_compiled_agrees_with_search_gate():
    p = _pieces("Камыш и цветы, мак и лаванда. Вновь и снова.")
    profile = Coordinate(p)
    search = Geometry(p, "cu")
    search.key = search.ref.key = profile.key
    for a, b in product(("", *p.tokens), repeat=2):
        assert profile._links(a, (), b) == search._links(a, (), b)
        assert profile._links(a, p.tokens, b) == search._links(a, p.tokens, b)
    assert profile.key != Contrast(p).key


def test_visible_addition_depends_on_actual_word_and_order():
    p = _pieces("Мосты и города, дороги и мосты.")
    q = Coordinate(p)
    old = Contrast(p)
    old.key = q.key
    assert q._links("мосты", (), "и") != old._links("мосты", (), "и")
    assert q._links("мост", (), "и") == old._links("мост", (), "и")
    assert q._links("и", (), "мосты") == old._links("и", (), "мосты")


def test_span_delta_and_channel_extraction():
    original = "Пришли весна и лето. Ко двору пришли осень и зима."
    p = _pieces(original)
    profile = Coordinate(p)
    for i, word in enumerate(p.tokens):
        a, b = p.starts[i], p.ends[i]
        for revised in ("мосты", "сад", "и", "снова", "деревья и ели"):
            if revised == word:
                continue
            e = Edit(a, b, revised)
            _, _, delta = profile.delta(e)
            t = apply(original, [e])
            other = Coordinate(_pieces(t))
            assert profile.value() ^ delta == other.value()
            assert len(list(other.symbols(4))) == 2
