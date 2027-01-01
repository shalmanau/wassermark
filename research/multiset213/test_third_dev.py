"""The T reader receives only prose, even after a group split or merge."""

from .test_codec import fixture
from .third_dev import EVENTS, T, evaluate, read16, strong


def test_strong_only_and_reordered_splits():
    text, bank = fixture()
    packet = strong(text, "00ad", T.geometry(text, bank))
    assert packet and packet.width == 41
    result = evaluate(packet, text, "00ad", "17")
    assert result["ready"] and all(result[ev] == "ok" for ev in EVENTS)
    fragments = packet.text[:-1].split(". ")[::-1]
    fragments[1] = fragments[1].replace(" ", ". ", 1)
    assert read16(". ".join(fragments)).message == "00ad"


def test_empty():
    assert read16("") is None and strong("", "00ad", None) is None
