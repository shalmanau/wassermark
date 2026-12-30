"""One fixed S104 schedule, exact error sets and blind serialization."""
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from wassermark import meaning_short_repair as short
from wassermark import meaning_text as old
from wassermark.meaning_frame import _EN, _RU
from wassermark.meaning_select import capacity

SCHEMES = ("q6", "q5", "q4", "q3", "q2", "mix5", "mix4", "mix3", "mix2",
           "mix", "reserve", "binary", "poly1", "long4", "short4", "lengths",
           "order4", "orderfit", "lexical")


def lattice(n):
    rows = [f"Один текст о событии {i}" for i in range(n)]
    text = ". ".join(rows) + "."
    offset = 0
    edits = []
    for i, row in enumerate(rows):
        edits.append(old.Edit(offset, offset+4, "Мой", 1+(i % 7)/10))
        offset += len(row)+2
    return text, edits


def test_exact_mass_of_canonical_short_frames():
    singles = _EN + _RU + _EN.upper() + _RU.upper()
    entries = list(singles) + ["".join(w) for a in (_EN, _RU) for w in product(a, repeat=2)]
    mass = Fraction()
    for word in entries:
        assert short._eligible(word)
        _, width = old.serialize(word)
        mass += Fraction(1, 1 << width)
    assert mass == Fraction(short._EXTRA, short._DEN)
    for x in ("", "1", "hi!", "ёрш", "aА", "яa", "Hu", "AB", "№", "Κ"):
        assert not short._eligible(x)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_volume_and_locator_bound(scheme):
    for n in [*range(1, 180), 255, 256, 257, 512, 1024, 1025, 4095, 65536, 1_000_001, 2**32-1]:
        s = short.schedule(n, scheme)
        assert s.labels <= s.check - int(s.reserve)
        assert 1 <= s.base <= s.maximum <= 6 and 0 <= s.extras < n
        mass = 1 + s.reserve*Fraction(short._EXTRA, short._DEN)
        assert mass*s.volume / (1 << s.check) <= Fraction(1, 2048)
        if n <= 180:
            widths = [s.width(i) for i in range(n)]
            assert sum(widths) == s.bits
            assert 1+sum((1 << w)-1 for w in widths) == s.volume


def test_example_bresenham_spacing_and_validation():
    spec = short.schedule(20, "mix3")
    assert (spec.base, spec.extras, spec.check, spec.volume) == (3, 14, 19, 253)
    assert [spec.width(i) for i in range(20)].count(4) == 14
    assert (short.schedule(84, "long4").check, short.schedule(84, "long4").reserve) == (18, True)
    with pytest.raises(IndexError):
        spec.width(20)
    for n in (False, 0, -1, 1.0, 1 << 32):
        with pytest.raises(ValueError):
            short.schedule(n, "reserve")
    with pytest.raises(ValueError):
        short.schedule(100, "unknown")


@pytest.mark.parametrize("scheme", ("q6", "mix2", "mix3", "mix4", "mix5",
                                   "mix", "reserve", "long4", "poly1"))
def test_every_single_symbol_error_has_a_unique_locator(scheme):
    for n in (1, 4, 7, 16, 17, 20, 33, 64, 84, 127, 128, 180):
        profile = short._Profile(old._pieces("А. "*n), scheme=scheme)
        s = profile.spec
        center = (123456789 << s.check) | (int(s.reserve) << (s.check-1))
        assert profile._repair(center) == (center, False)
        seen = {0}
        for i in range(n):
            for d in range(1, 1 << s.width(i)):
                shift = profile._symbol(i, d)
                assert profile._repair(center ^ shift) == (center, True)
                label = shift & ((1 << s.labels)-1)
                assert label not in seen
                seen.add(label)
        assert len(seen) == s.volume


def test_forbidden_short_symbol_and_out_of_bounds_index():
    profile = short._Profile(old._pieces("А. "*20), scheme="mix3")
    s = profile.spec
    for i in range(s.n):
        if s.width(i) < s.maximum:
            u = short._rotate(1 << s.width(i), i, s.maximum)
            label = u | old._polynomial_product(i, u) << s.maximum
            assert profile._repair(label) == (None, False)
    assert profile._repair(1 << s.maximum) == (None, False)
    assert profile._repair(1 | (s.n << s.maximum)) == (None, False)
    binary = short._Profile(old._pieces("А. "*84), scheme="long4")
    assert binary._repair(85) == (None, False)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_column_linearity_and_exact_recalculation_after_edits(scheme):
    text, edits = lattice(84)
    p = old._pieces(text)
    options = dict(scheme=scheme, vocabulary=frozenset({"мой"}))
    profile = short._Profile(p, **options)
    rng = Random(104)
    for i in range(p.n):
        a, b = rng.randrange(64), rng.randrange(64)
        assert profile._symbol(i, a ^ b) == profile._symbol(i, a) ^ profile._symbol(i, b)
    # This operation changes a token count and can change the parity of all
    # later long words in the same sentence.
    edits[5] = old.Edit(edits[5].start, edits[5].end, "Весьма новый")
    chosen = edits[::5]
    expected = profile.value()
    for edit in chosen:
        expected ^= profile.delta(edit)[2]
    rendered = old.apply(text, chosen)
    assert short._Profile(old._pieces(rendered), **options).value() == expected


def test_compared_baseline_is_original_a_plus():
    text, edits = lattice(47)
    p = old._pieces(text)
    left = old._Profile(p, True, old.SEED)
    right = short._Profile(p, old.SEED, "q6")
    assert left.value() == right.value()
    assert left.read() == right.read()
    assert old._options(p, left, edits, 1024) == old._options(p, right, edits, 1024)
    for message in ("h", "hu", "Я"):
        assert short.encode(text, message, edits, scheme="q6", protect=True) == old.encode(
            text, message, edits, protect=True)


def test_tolerate_one_check_bit_only_inside_registered_classes():
    profile = short._Profile(old._pieces("А. "*84), scheme="long4")
    for x in ("h", "Ю", "ія", "hu", "яя", "№", "  ", "HU", "hя", "ab ", "ю!", "8"):
        frame, width = old.serialize(x)
        assert profile.check + width <= profile.spec.bits
        projected = (frame << profile.check) | (1 << (profile.check-1))
        profile.value = lambda: projected
        read = profile.read()
        if short._eligible(x):
            assert read == old.Decoded(x, True)
        else:
            assert read is None
        projected ^= 1 << (profile.check-2)
        assert profile.read() is None


@pytest.mark.parametrize("scheme", ("long4", "orderfit", "mix4", "reserve"))
def test_blind_read_after_replacing_a_whole_group(scheme):
    text, edits = lattice(84)
    # Distinct neighbours exercise independent transition columns.
    for i in range(84):
        text = text.replace("текст", f"{i:05d}", 1)
    packet = short.encode(text, "hu", edits, scheme=scheme, protect=True)
    assert packet and packet.protected
    p = old._pieces(packet.text)
    for i in range(p.n):
        a = p.groups.index(i)
        b = a + p.groups.count(i) - 1
        damaged = packet.text[:p.starts[a]] + "Повторная редакция" + packet.text[p.ends[b]:]
        result = short.decode(damaged, scheme=scheme)
        assert result and result.protected and result.message == "hu"


def test_invalid_inputs_and_unchanged_compact_b():
    for text in ("", "?!", "   "):
        assert short.encode(text, "h", ()) is None and short.decode(text) is None
    text, edits = lattice(47)
    assert short.encode(text, " " * 4, edits) is None
    assert short.encode(text, "a" * 97, edits) is None
    assert short.encode("Продолжение следует.", "✈", ()) is None
    compact = short.encode(text, "h", edits, protect=False, scheme="long4")
    assert compact and not compact.protected
    assert old.decode(compact.text) == short.decode(compact.text, scheme="long4")


def test_binary_whole_group_conflict_for_nonlinear_projection():
    text, edits = lattice(84)
    p = old._pieces(text)
    profile = short._Profile(p, scheme="order4")
    other = old.Edit(5, 10, "миг")
    choices, _ = old._options(p, profile, (edits[0], other), old.WIDTH)
    assert len(choices) == 1 and capacity(choices) == 1
    assert profile.delta(old.Edit(0, 10, "Отдельно. Ещё текст")) is None
