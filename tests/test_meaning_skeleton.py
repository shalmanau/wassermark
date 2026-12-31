"""Actual text-only reads across heterogeneous one-word interventions."""

from pathlib import Path
from random import Random
import re
import pytest

from wassermark.meaning_skeleton import Skeleton, TYPES, classify, frame, parse
from wassermark.meaning_text import Edit, apply, _pieces
from wassermark.meaning_boundary import columns
from wassermark.meaning_select import select
from wassermark.meaning_bag import read


def test_freeze_is_learned_outside_test():
    pytest.importorskip("pyarrow")
    from research.meaning_skeleton.export import export

    assert export() == Path("src/wassermark/meaning_carriers.json").read_text()
    assert len(TYPES) == 605


@pytest.mark.parametrize(
    "message", ["да", "sos", "test", "00000000", "ffffffff", "F000BA1a", "Я!b"]
)
def test_skeleton_framing_is_lossless(message):
    v, n = frame(message)
    assert parse(v | (Random(n).getrandbits(256) << n)) == message
    assert parse(v ^ 1) is None


def test_selected_and_unselected_words():
    assert classify("контрпример") == classify("булыжник") == "*"
    assert classify("в") == "в"
    assert classify("5678") == classify("999")
    before = _pieces("В августе появились цыплята. Погода тёплая.")
    replaced = _pieces("В августе появились утята. Погода тёплая.")
    assert Skeleton(before).value() == Skeleton(replaced).value()


def test_single_class_change_and_neighboring_phrase():
    source = " ".join(
        f"В августе 1984 года экспедиция номер {i} вернулась домой." for i in range(96)
    )
    opts = [Edit(*m.span(), "1984-го") for m in re.finditer("1984 года", source)]
    p = Skeleton(_pieces(source))
    message = "001234ab"
    raw, width = frame(message)
    choices, variants = columns(p, opts, width)
    picks = select(choices, (p.value() ^ raw) & ((1 << width) - 1), width)
    assert picks
    packet = apply(source, [variants[i] for i in picks])
    for s in (
        packet,
        packet.replace("экспедиция", "делегация", 1),
        " ".join(packet.lower().replace("ё", "е").split()),
    ):
        assert Skeleton(_pieces(s)).read() == message
        found = read(s)
        assert found.message == message and found.method == "H"
