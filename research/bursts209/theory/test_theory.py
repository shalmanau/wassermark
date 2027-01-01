"""Finite checks for the counting and list statements in README.md."""

from collections import Counter
from fractions import Fraction
from functools import reduce
from itertools import product
from operator import xor

import pytest

from wassermark.meaning_burst import messages
from wassermark.meaning_channel import CHECKS, GROUP_BITS, Found, recover
from wassermark.meaning_contrast import Contrast
from wassermark.meaning_spread import Layer
from wassermark.meaning_text import _pieces
from .audit import audit, control_rank, null_bound, raw_dimensions

P = (22, 21, 15, 26, 31, 21, 0, 11, 14, 3, 9)
LONG = (17, 13, 20, 31, 27, 10, 0, 5, 13, 3, 3) + (0,) * 13


def test_sizes_of_forward_and_inverse_sets():
    for q in (2, 3):
        for n in range(1, 5):
            size = 1 + n * (q - 1)
            for k in range(5):
                inverse = Counter()
                for c in product(range(q), repeat=n):
                    outputs = {
                        c[:i] + z + c[i + 1 :]
                        for i in range(n)
                        for z in product(range(q), repeat=k)
                    }
                    runs = 1 + sum(a != b for a, b in zip(c, c[1:]))
                    assert len(outputs) == (size * q ** (k - 1) if k else runs)
                    inverse.update(outputs)
                assert len(inverse) == q ** (n + k - 1)
                assert set(inverse.values()) == {size}


def test_rank_breakpoints_and_null_bound():
    # For fixed field degree, later lengths only append matrix columns.
    for n in (5, *(2**d + 1 for d in range(5, 13))):
        assert control_rank(n) == Layer(n).r + CHECKS["P"]
    # Each term increases between jumps. Also cover the very small ranks.
    stops = {n + k - 1 for n in (1, 2, 3, 4, *(2**d for d in range(5, 14))) for k in (2, 3, 4)}
    assert max(map(null_bound, stops)) == null_bound(8193) == Fraction(380883, 67108864)
    assert null_bound(50) == Fraction(4467, 1048576)
    assert null_bound(8196) == 0


def test_published_raw_windows_in_every_field():
    for n in (24, *(2**d + 1 for d in range(5, 13))):
        layer = Layer(n)
        width = layer.r + CHECKS["P"] + 1
        for start, changes, payload in (
            (0, (9, 5, 17, 29), 0x06C2552E),
            (21, (6, 12, 10), 0x4E5C15B2),
        ):
            delta = reduce(xor, (layer.column(start + j, x) for j, x in enumerate(changes)))
            assert delta % (1 << width) == 0
            assert (delta >> width) % (1 << 32) == payload
        assert raw_dimensions(n, 0, 3) == (19, 20)
        assert raw_dimensions(n, 21, 2) == (14, 15)
        assert raw_dimensions(n, 0, 4) == (min(22, width), 25)


def test_two_clean_packets_share_the_same_received_text():
    tail = ". будет. место. лет. встреча. куда. рынок. новый"
    one = "почему. место. были. позже" + tail
    two = "будет. последнего. ранее. вместе" + tail
    assert recover(one) == Found("8187afc1", "P")
    assert recover(two) == Found("8745faef", "P")
    assert tuple(Contrast(_pieces(one)).symbols(GROUP_BITS)) == P
    for k in (3, 4):
        a, b = one.split(". "), two.split(". ")
        y = b[:k] + a[1:]
        assert y == b[:k] + a[1 : k + 1] + b[k + 1 :]
        seq = tuple(Contrast(_pieces(". ".join(y))).symbols(GROUP_BITS))
        assert {m for _, _, _, m in messages(seq, (k,))} == {"8187afc1", "8745faef"}


def _brute(seq, site, k, sizes):
    msg = next(messages(seq, (1,)))[-1]
    histogram = Counter()
    rivals = 0
    for z in product(range(32), repeat=k):
        y = seq[:site] + z + seq[site + 1 :]
        matches = {h for h, _, _, m in messages(y, sizes) if m != msg}
        histogram.update(matches)
        rivals += bool(matches)
    return rivals, tuple((h, histogram[h]) for h in sizes)


@pytest.mark.parametrize(
    "seq,site,k", [(P, 0, 0), (P, 10, 1), (P, 0, 2), (LONG, 21, 2)]
)
def test_audit_against_direct_enumeration(seq, site, k):
    sizes = tuple(range(5))
    result = audit(seq, site, k, sizes=sizes)
    assert _brute(seq, site, k, sizes) == (result.competing, result.by_width)
    assert result.total == 32**k
    if result.example:
        e = result.example
        y = seq[:site] + e.replacement + seq[site + 1 :]
        assert (e.start, e.message) in {(i, m) for _, i, _, m in messages(y, (e.width,))}
        assert e.message != result.message


def test_four_symbol_union_and_restricted_list():
    result = audit(P, 0, 4)
    assert result.by_width == ((0, 674), (1, 515), (2, 578), (3, 385), (4, 361))
    assert result.unique == Fraction(1048576 - 2506, 1048576)
    assert audit(P, 0, 2, sizes=(2, 3, 4)).competing == 0
    with pytest.raises(ValueError):
        audit(P, 0, 2, sizes=(3, 4))
    with pytest.raises(ValueError):
        audit((32,) + P, 0, 1)
    with pytest.raises(ValueError):
        audit((P[0] ^ 1,) + P[1:], 0, 1)


def test_residue_class_sums_separate_short_supports():
    # The all-symbol XOR implies the last class parity from the others.
    layer = Layer(9, 2)
    for k in (2, 3, 4):
        for i in range(layer.n - k):
            for delta in product(range(4), repeat=k + 1):
                if not any(delta):
                    continue
                sums = [0] * k
                checks = 0
                for j, x in enumerate(delta, i):
                    sums[j % k] ^= x
                    checks ^= layer.column(j, x)
                assert any(sums[:-1]) or checks % (1 << layer.r)


def test_bonus_rank_conditions_and_bound():
    from wassermark import meaning_alphabets as alpha
    from wassermark import meaning_compact as language
    from wassermark import meaning_frame as standard
    from wassermark import meaning_message as frame
    from .audit import _columns, _rank

    assert GROUP_BITS == 5 and CHECKS["P"] == 9
    assert frame.MAX_BITS == 96
    assert language.MAX_BITS + 2 == 82
    assert alpha._MAX_WIDTH - alpha.CHECK + 3 == 31
    assert max(x.width for x in standard._short()) == 16
    assert all(
        spec.width <= 16
        for start, spec in standard._RECORDS
        if start >= 1 << (standard._DEPTH - 4)
    )
    lengths = {
        8 * n + min(tag + 1, 6) for n, tag in frame._RAW.items()
    } | {8 * n + 9 for n in frame._OTHER}
    assert lengths == {17, 25, 33, 45, 57, 65, 70, 81, 89, 97}

    for n in (24, *(2**d + 1 for d in range(5, 13))):
        layer = Layer(n)
        width = layer.r + 9 + 96 + 2
        assert _rank(_columns(layer, 0, n), width) == width
    for n in range(5, 24):
        layer = Layer(n)
        cols = list(_columns(layer, 0, n))
        b = layer.r + 9
        assert _rank(cols, b + 1) == b + 1
        if n < 11:
            continue
        assert _rank(cols, b + 33) == b + 33
        for width in lengths:
            if width <= 5 * n - b:
                # The nine leading bits determine every raw branch's length.
                mask = ((1 << (b + 9)) - 1) | (3 << (b + width))
                assert _rank((v & mask for v in cols), b + width + 2) == b + 11
        if n == 11:
            assert _rank(cols, b + 35) == b + 34
        if n == 20:
            for width in range(1, 82):
                assert _rank(cols, b + width + 2) > _rank(cols, b + width)
        if n >= 21:
            assert _rank(cols, b + 84) == b + 84
    stops = set(range(1, 28)) | {
        2**d + k - 1 for d in range(5, 14) for k in (2, 3, 4)
    }
    assert max(null_bound(m, suffix=2) for m in stops) == Fraction(380883, 268435456)
    assert null_bound(20, suffix=2) == Fraction(756327, 536870912)


def test_bonus_collisions_and_count():
    from wassermark.meaning_burst import prepared

    one = "почему. место. были. позже. будет. место. лет. встреча. куда. рынок. новый"
    assert prepared(one, "8187afc1")
    for n in (11, *(2**d + 1 for d in range(5, 13))):
        layer = Layer(n)
        width = layer.r + CHECKS["P"] + 1
        delta = reduce(xor, (layer.column(i, x) for i, x in enumerate((9, 5, 17, 29))))
        assert (delta >> (width + 32)) & 3 == 0
        assert raw_dimensions(n, 0, 3, suffix=2) == (19, 20)
        if n >= 24:
            assert raw_dimensions(n, 21, 2, suffix=2) == (15, 15)
    for n in (376, 513, 1025, 2049, 4097):
        layer = Layer(n)
        width = layer.r + CHECKS["P"] + 1
        delta = reduce(xor, (layer.column(i, x) for i, x in enumerate((14, 28, 18), 373)))
        assert delta % (1 << width) == 0
        assert (delta >> width) % (1 << 34) == 0x131D4575
    for k, expected in ((2, 0), (3, 5), (4, 315)):
        assert audit(P, 0, k, sizes=(2, 3, 4), suffix=2).competing == expected


def test_full_four_symbol_count_by_independent_vectorized_enumeration():
    """Evaluate every replacement tuple, with no pruning by affine solutions."""
    import numpy as np
    from wassermark.meaning_channel import admissible
    from wassermark.meaning_message import pack

    total = 32**4
    idx = np.arange(total, dtype=np.uint32)
    y = tuple((idx >> (5 * r)) & 31 for r in range(4)) + P[1:]
    raw, bits = pack("8187afc1")
    rival = np.zeros(total, dtype=np.uint8)
    bonus = np.zeros(total, dtype=np.uint8)
    for h in range(5):
        n = len(y) + 1 - h
        layer = Layer(n)
        width = layer.r + 9
        mask = (1 << (width + bits)) - 1
        table = np.array(
            [[layer.column(i, x) & mask for x in range(32)] for i in range(n)],
            dtype=np.uint64,
        )
        for i in range(n):
            pos = y[:i] + (0,) + y[i + h :]
            v = np.full(total, layer.offset & mask, dtype=np.uint64)
            for j, symbols in enumerate(pos):
                v ^= table[j, symbols]
            x = v & 31
            v ^= table[i, x]
            keep = ((v & ((1 << width) - 1)) == 0) & (v != raw << width)
            for z in np.flatnonzero(keep):
                candidate = tuple(
                    int(w[z]) if isinstance(w, np.ndarray) else w
                    for w in pos[:i] + (x,) + pos[i + 1 :]
                )
                data = layer.value(candidate) >> width
                other = admissible(data, n, 9)
                if other is not None and other != "8187afc1":
                    rival[z] |= 1 << h
                    if not (data >> pack(other)[1]) & 3:
                        bonus[z] |= 1 << h
    assert np.count_nonzero(rival) == 2506
    assert np.count_nonzero(rival >> 2) == 1320
    assert np.count_nonzero(bonus >> 2) == 315


def test_linear_suffix_separates_nearby_raw_centres():
    from .audit import _columns, _rank
    from .suffix import RAW, compare, tail

    for d in range(5, 14):
        n = 1 << d
        layer = Layer(n)
        prefix = layer.r + 10
        cols = list(_columns(layer, 0, n))
        checks = []
        leading = []
        for c in cols:
            data = c >> prefix
            bonus = ((data >> 32) & 3) ^ tail(data & RAW, d)
            checks.append(c % (1 << prefix) | bonus << prefix)
            leading.append(c % (1 << (prefix + 8)) | bonus << (prefix + 8))
        # Verify rank on the shortest relevant length of this degree.
        minimum = 11 if d == 5 else n // 2 + 1
        assert _rank(leading[: 5 * minimum], prefix + 10) == prefix + 10
        # Direct rank check, independent of the nullspace enumeration.
        groups = 4 if d <= 9 else 3
        for i in range(n - groups + 1):
            window = checks[5 * i : 5 * (i + groups)]
            assert _rank(window, prefix + 2) == 5 * groups
        if d > 9:
            expected = ((53, 32), (109, 77), (236, 192), (482, 415))
            assert compare(d, 3) == expected[d - 10]
