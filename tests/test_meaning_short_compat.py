"""Backward-compatible protected reading and the writer's old-A certificate."""
from fractions import Fraction
from random import Random

import pytest

from wassermark import meaning_short_compat as compat
from wassermark import meaning_text as old
from wassermark.meaning_select import Choice, select


def lattice(n=84):
    parts = [f"Один {i:05d} документ." for i in range(n)]
    text = " ".join(parts)
    edits = []
    start = 0
    for part in parts:
        edits.append(old.Edit(start, start+4, "Мой"))
        start += len(part)+1
    return text, edits


def test_exact_budget_range():
    assert not compat.budget(0)
    assert not compat.budget(64)
    assert not compat.budget(65)
    assert compat.budget(84) == compat.Budget(18, 4)
    for n in [*range(1, 30001), *(2**i-1 for i in range(16, 33))]:
        g = old.check_width(n, True)
        units = 1 << (g-old.CHECK)
        old_labels = 1 + old.MASK*n
        limits = compat.budget(n)
        if limits is None:
            continue
        assert n >= 64
        assert n.bit_length() < limits.check
        assert limits.check <= g-5
        denom = 1 << limits.suffix
        # Exact prefix masses times 256 and the old denominator.
        assert (old_labels*256*denom + (n+1)*(2*59*denom+197)*(1 << (g-limits.check))
                <= units*256*denom)
    for n in (-1, 1 << 32, False, 2.5):
        with pytest.raises(ValueError):
            compat.budget(n)


def test_extra_suffix_after_an_arbitrary_frame():
    text, _ = lattice()
    p = old._pieces(text)
    rule = compat.budget(p.n)
    profile = compat._Extra(p, old.SEED, rule)
    for word in ("h", "ё", "З", "hu", "44", "Олег", "x—y", "🏛"):
        frame, size = old.serialize(word)
        initial = frame << rule.check
        assert profile.check + size + rule.tail(word) <= p.n
        for bit in (0, 1):
            value = initial | bit << (profile.check-1)
            profile.value = lambda: value
            assert bool(profile.read()) == (not bit or rule.spare(word))
        for bit in range(rule.tail(word)):
            value = initial | 1 << (rule.check+size+bit)
            assert profile.read() is None
        value = initial | 1 << (rule.check+size+rule.tail(word))
        assert profile.read() == old.Decoded(word, True)


def test_explicit_ambiguity_and_legacy_order():
    first = old.Decoded("old", True, True)
    second = old.Decoded("next", True, False)
    last = old.Decoded("compact", False, False)
    assert compat._resolve(first, second, last).records == (first,)
    assert compat._resolve(None, None, last).message == "compact"
    reading = compat._resolve(None, second, last)
    assert reading.status == "ambiguous"
    assert reading.message is None and reading.messages == ("next", "compact")
    assert compat._resolve(None, second, old.Decoded("next", False)).records == (second,)
    assert compat.decode("").status == "empty"


def test_real_ambiguous_measurements_do_not_erase_a_compact_message():
    text, edits = lattice()
    p = old._pieces(text)
    extra = compat._Extra(p, old.SEED, compat.budget(p.n))
    variants, deltas, target, width = extra.problem(edits, "h")
    compact = old._Profile(p, False, old.SEED)
    frame, count = old.serialize("q")
    mask = (1 << (count+old.CHECK))-1
    other = ((frame << old.CHECK) ^ compact.value()) & mask
    options = []
    for edit, d in zip(variants, deltas, strict=True):
        a, b, change = compact.delta(edit)
        options.append(Choice(a, b, d | ((change & mask) << width), edit.cost))
    chosen = select(options, target | (other << width), width+old.CHECK+count)
    assert chosen is not None
    rendered = old.apply(text, [variants[i] for i in chosen])
    assert old.decode(rendered) == old.Decoded("q", False)
    assert compat.certified(rendered, "h")
    result = compat.decode(rendered)
    assert result.status == "ambiguous"
    assert result.messages == ("h", "q")


def test_certificate_matches_direct_radius_enumeration():
    profile = old._Profile(old._pieces("Дома. "*23), True, old.SEED)
    errors = compat._errors(profile)
    rng = Random(10481)
    center = old.serialize("q")[0] << profile.check
    difference = profile._symbol(2, 13) ^ profile._symbol(14, 8)
    for value in (center, center^difference, *(rng.getrandbits(1024) for _ in range(12))):
        for message in ("h", "q"):
            profile.value = lambda: value
            safe = compat._certified(profile, errors, message)
            expected = True
            for delta in errors.values():
                profile.value = lambda: value ^ delta
                other = profile.read()
                if other and other.message != message:
                    expected = False
                    break
            assert safe == expected
    profile.value = lambda: center ^ difference
    assert not compat._certified(profile, errors, "h")


@pytest.mark.parametrize("message", ("h", "я", "hu", "Ю"))
def test_certified_new_packet_survives_every_group(message):
    text, edits = lattice()
    record = compat.encode_extra(text, message, edits)
    assert record and record.protected
    assert compat.certified(record.text, message)
    assert not compat.certified(record.text, message+"a")
    check = compat.decode(record.text)
    assert check.status == "ok" and check.message == message
    p = old._pieces(record.text)
    for i in range(p.n):
        first = p.groups.index(i)
        last = first + p.groups.count(i)-1
        changed = record.text[:p.starts[first]] + "Полностью новый текст" + record.text[p.ends[last]:]
        reading = compat.decode(changed)
        assert message in reading.messages and reading.records[0].protected


def test_legacy_a_and_b_remain_readable():
    text, edits = lattice()
    for protect in (False, True):
        previous = old.encode(text, "h", edits, protect=protect)
        assert previous
        reading = compat.decode(previous.text)
        assert old.decode(previous.text) in reading.records
        if protect:
            assert compat.encode(text, "h", edits, protect=True) == previous
            p = old._pieces(previous.text)
            for i in range(p.n):
                k = p.groups.index(i)
                other = previous.text[:p.starts[k]] + "Соседний" + previous.text[p.ends[k]:]
                assert compat.decode(other).message == "h"


def test_disabled_and_invalid_writes():
    text, edits = lattice(65)
    assert not compat.encode_extra(text, "h", edits)
    assert not compat.certified(text, "h")
    assert not compat.encode_extra(text, " ", edits)
    assert not compat.encode("", "h", ())
    assert not compat.encode(text, "a"*97, edits)
