from itertools import combinations, product
import math
from random import Random
from types import SimpleNamespace

import pytest

from wassermark.meaning_code import (
    MeaningCode, deserialize, serialize, serialized_width,
    _indels, _shift_conflict, _two_less, _two_more,
)


KEY = bytes(range(32))


def _xor(x, rows):
    s = 0
    for bit, row in zip(x, rows, strict=True):
        if bit:
            s ^= row
    return s


def _insert(x):
    for i in range(len(x) + 1):
        for b in (0, 1):
            yield x[:i] + (b,) + x[i:]


def _remove(x):
    for i in range(len(x)):
        yield x[:i] + x[i + 1:]


def _toggle(x):
    for i in range(len(x)):
        yield x[:i] + (x[i] ^ 1,) + x[i + 1:]


def test_serialization_is_self_delimiting_and_lossless():
    rng = Random(4441)
    strings = ["", "0", "7", "\0", "Я", "Ёж", "ёж", "May 2026 г.", "中文𐐒", "42\0😺"]
    cases = [s.encode() for s in strings] + [bytes([j]) for j in range(256)]
    cases += [rng.randbytes(n) for n in range(2, 128)]
    cases += [b"\x00" * n for n in (1, 2, 3, 5, 6, 8, 63, 512, 2048)]
    cases += ["ю".encode() * n for n in range(1, 64)]
    for s in strings:
        assert serialize(s) == serialize(s.encode())
    for data in cases:
        value, width = serialize(data)
        assert deserialize(value, width) == data
        assert deserialize((0xBEEF << width) | value, width + 16) == data
        assert serialized_width(data) == width <= serialized_width(len(data))
        assert deserialize(value & ((1 << (width - 1)) - 1), width - 1) is None
    assert serialized_width("7") == 5
    assert serialized_width("Я") < serialized_width(2)
    assert serialized_width("Текст 2026") < serialized_width(len("Текст 2026".encode()))
    # Generic representations of promoted digits and a noncanonical compact byte.
    assert deserialize((ord("4") << 2) | 1, 10) is None
    assert deserialize((ord("a") << 6) | 54, 14) is None
    assert deserialize(30, 40) is None  # unfinished gamma code
    assert deserialize(0, 0) is None


def test_prefix_free_for_all_two_byte_strings():
    for i in range(65536):
        data = i.to_bytes(2, "little")
        assert deserialize(*serialize(data)) == data


@pytest.mark.parametrize("n", [31, 32, 63, 64, 127, 128, 255, 256])
def test_default_protects_every_individual_edit_without_side_information(n):
    rng = Random(830 + n)
    x = tuple(rng.randrange(2) for _ in range(n))
    raw = b"8" if n < 60 else b"\x00\xff"
    writer = MeaningCode(KEY)
    out = writer.encode(x, [1.] * n, raw)
    assert out and out.changed == tuple(i for i in range(n) if x[i] != out.bits[i])
    reader = MeaningCode(KEY)
    assert reader.certify(out.bits)
    clean = reader.decode(out.bits)
    assert clean.detected and not clean.corrected and clean.data == raw
    for reason, changes in (("substitution", _toggle), ("insertion", _insert),
                            ("deletion", _remove)):
        for edited in changes(out.bits):
            result = reader.decode(edited)
            assert result.data == raw and result.corrected
            assert result.reason == reason
            assert result.p == reader.false_alarm(len(edited)) <= .001


@pytest.mark.parametrize("sync,correct", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("alpha", [.01, .001])
def test_profiles_rank_and_bounds(sync, correct, alpha):
    code = MeaningCode(KEY, alpha=alpha, correct=correct, sync=sync)
    for n in range(2049):
        assert 0 <= code.false_alarm(n) <= alpha
    x = (1, 0) * 55
    costs = [None if i % 4 == 0 else (i % 7) + .5 for i in range(len(x))]
    for data in [b"", "Я", "q", b"\x00\xff", "Май", "🙂"]:
        result = code.encode(x, costs, data)
        assert result
        assert result.required == code.required(len(x), data)
        assert result.rank == code.rank(costs, data)
        assert result.cost == sum(costs[j] for j in result.changed)
        assert code.certify(result.bits)
        message = code.decode(result.bits)
        assert message.data == (data.encode() if isinstance(data, str) else data)
        if isinstance(data, str):
            assert message.utf8 == data
        if data == b"\x00\xff":
            assert message.utf8 is None
        if correct:
            assert all(code.decode(y).data == message.data for y in _toggle(result.bits))
    assert code.rank(costs, 1000) == 0
    assert code.encode(x, costs, "x" * 1000) is None
    assert code.encode(x, [None] * len(x), b"X") is None
    assert code.required(len(x), 1) > code.required(len(x), "5")
    assert code.decode([]).reason == "short"
    assert code.decode([0]).p == 1.


def test_long_binary_and_cyrillic_are_not_limited_to_eight_bytes():
    raw = b"\0" * 4 + bytes(range(26)) + " передача за границей 64 бит".encode()
    writer = MeaningCode(KEY)
    out = writer.encode([0] * 720, [1.] * 720, raw)
    assert out and out.required > 64
    reader = MeaningCode(KEY)
    assert reader.decode(out.bits).data == raw
    assert reader.decode(out.bits[1:]).data == raw
    assert reader.decode(out.bits + (0,)).data == raw


def test_weighted_solver_matches_exhaustive_small_search_and_partial_rank():
    reader = MeaningCode(KEY, alpha=.01, sync=False, correct=False)
    n = 36
    target = b"0"
    y = reader.encode([0] * n, [1] * n, target).bits
    # Fewer free positions than equations, even though a solution is known.
    x = tuple(bit ^ (i < 9) for i, bit in enumerate(y))
    prices = [.0, 1., 1., 3., 1., 2., .5, .25, 1.] + [math.inf, None] + [None] * (n - 11)
    r = reader.encode(x, prices, target)
    assert r and r.rank < r.required
    assert r.rank == reader.rank(prices, target)
    assert set(r.changed) <= set(range(9))
    best = math.inf
    for z in product((0, 1), repeat=9):
        trial = z + x[9:]
        if reader.decode(trial).data == target:
            best = min(best, sum(prices[i] for i in range(9) if z[i] != x[i]))
    assert r.cost == best
    # With a nontrivial nullspace, the cheapest point can avoid a high price.
    varied = [1., 10., 4., 1., 0., 1., 3., 6., 1., .25, .75, 4., 1., 8.] + [None] * (n - 14)
    out = reader.encode(x, varied, target)
    assert out and out.rank < 14
    cheapest = min(sum(varied[i] for i in range(14) if z[i] != x[i])
                   for z in product((0, 1), repeat=14)
                   if reader.decode(z + x[14:]).data == target)
    assert out.cost == cheapest


def test_indel_residuals_and_fast_conflicts_match_small_exhaustive_edits():
    rng = Random(29875)
    for n in range(2, 8):
        for x in product((0, 1), repeat=n):
            # Deliberately small guard spaces make false and true conflicts common.
            layouts = {k: SimpleNamespace(n=k, check=tuple(rng.sample(range(1, 16), k)),
                                          start=rng.randrange(16))
                       for k in range(n - 2, n + 3)}
            for step, edit in ((1, _insert), (-1, _remove)):
                one = layouts[n + step]
                expected = {y: _xor(y, one.check) ^ one.start for y in edit(x)}
                got = {}
                for residual, i, bit in _indels(x, one):
                    y = x[:i] + x[i + 1:] if bit is None else x[:i] + (bit,) + x[i:]
                    assert y not in got
                    got[y] = residual
                assert got == expected
                two = layouts[n + 2 * step]
                fast = _two_more if step == 1 else _two_less
                assert fast(x, two) == any(_xor(z, two.check) == two.start
                                            for y in expected for z in edit(y))
            rows = layouts[n].check
            start = _xor(x, rows)
            shifted = (x[:i] + x[i + 1:j + 1] + (b,) + x[j + 1:]
                       for i, j in combinations(range(n), 2) for b in (0, 1))
            assert _shift_conflict(x, rows) == any(z != x and _xor(z, rows) == start
                                                   for z in shifted)


def test_certificate_agrees_with_brute_force_neighborhoods_and_rejects_ambiguity():
    rng = Random(7833)
    both = set()
    for _ in range(40):
        n = rng.randrange(26, 42)
        reader = MeaningCode(rng.randbytes(32), alpha=.01)
        x = tuple(rng.randrange(2) for _ in range(n))
        # Force x to be a guard center, without requiring that its frame is valid.
        own = reader._layout(n)
        own.start = _xor(x, own.check)
        conflict = any(z != x for change in (_toggle, _remove, _insert)
                       for y in change(x) for z, _ in reader._centers(y))
        assert reader._isolated(x) == (not conflict)
        both.add(conflict)
    assert both == {False, True}
    code = MeaningCode(KEY)
    marked = code.encode([0] * 64, [1] * 64, b"a")
    assert marked
    longer = code._layout(65)
    longer.start = _xor(marked.bits + (0,), longer.check)
    assert code.decode(marked.bits).reason == "ambiguous"
    assert not code.certify(marked.bits)


def test_input_validation():
    with pytest.raises(ValueError):
        MeaningCode(b"short")
    with pytest.raises(ValueError):
        MeaningCode(KEY, correct=False)
    with pytest.raises(ValueError):
        MeaningCode(KEY, alpha=.025)
    with pytest.raises(TypeError):
        serialize(1)
    with pytest.raises(ValueError):
        serialized_width(-2)
    for value, width in ((-1, 2), (4, 2), (0, -1), (False, 1)):
        with pytest.raises(ValueError):
            deserialize(value, width)
    reader = MeaningCode(KEY)
    for invalid in ([2], [1.5], ["0"], [-1]):
        with pytest.raises(ValueError):
            reader.decode(invalid)
    for invalid in ([-1], [float("nan")], [float("-inf")], []):
        with pytest.raises(ValueError):
            reader.encode([1], invalid, b"x")
    with pytest.raises(ValueError):
        reader.false_alarm(-1)
