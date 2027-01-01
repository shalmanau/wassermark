"""Automatic and explicitly prearranged records have different contracts."""

import pytest

from wassermark.meaning_channel import (
    Found,
    GROUP_BITS,
    PROFILES,
    Protected,
    receive_fixed,
    recover,
)
from wassermark.meaning_contrast import Contrast
from wassermark.meaning_text import Edit, _pieces
from wassermark.meaning_transport import send_fixed, write


def bank(n=90):
    texts = []
    edits = []
    for i in range(n):
        a, b = [
            ("сейчас", "теперь"),
            ("ранее", "раньше"),
            ("более", "свыше"),
            ("после", "вслед за"),
            ("позже", "позднее"),
            ("снова", "вновь"),
            ("включая", "в том числе"),
            ("около", "порядка"),
        ][i % 8]
        fragment = f"Проект {i} "
        start = sum(map(len, texts)) + len(fragment)
        texts.append(fragment + a + " доступен всем участникам. ")
        edits.append(Edit(start, start + len(a), b, 1, "form"))
    return "".join(texts), edits


@pytest.mark.parametrize("mode", PROFILES)
def test_fixed_delivery(mode):
    text, edits = bank()
    for value in (0x1234, 0x0000):
        q = send_fixed(text, value, 16, edits, mode)
        assert q and q.edits
        assert receive_fixed(q.text, 16, mode) == value
    assert receive_fixed(text, 16, "V") is not None
    assert receive_fixed("", 16, mode) is None


@pytest.mark.parametrize("mode", PROFILES)
def test_self_describing_delivery(mode):
    text, edits = bank()
    message = "встретимся завтра"
    q = write(text, message, edits, modes=(mode,), compatibility=False)
    assert q and q.edits and q.protected == (mode == "P")
    assert recover(q.text) == Found(message, mode)
    assert recover("  ".join(q.text.upper().split())) == Found(message, mode)
    if mode == "P":
        for i in (0, 1, 7, 30, 89):
            modified = q.text.split(". ")
            modified[i] = "У фразы совершенно другая длина и другие слова"
            got = recover(". ".join(modified))
            assert got and got.message == message and got.method == "P"


def test_projected_wire_is_consistent():
    a, b = bank()
    p = _pieces(a)
    pr = Protected(p)
    assert tuple(pr.symbols()) == tuple(Contrast(p).symbols(GROUP_BITS))
    assert pr.value() == pr.layer.value(tuple(pr.symbols()))


def test_limits():
    text, edits = bank(4)
    for bits in (False, 0, 97, -1, 1.0):
        with pytest.raises(ValueError):
            receive_fixed(text, bits)
        with pytest.raises(ValueError):
            send_fixed(text, 1, bits, edits)
    assert not write(text, "12345678", edits)
    assert not write("", "x", edits)
    assert not write(text, "", edits)
    with pytest.raises(ValueError):
        send_fixed(text, 16, 4, edits)
