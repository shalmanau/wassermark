"""Public check semantics and width preservation independent of the corpus."""

from types import SimpleNamespace

from ..codec import Book
from ..joint import Joint
from . import codec


def test_standard_checksum_and_exact_spelling():
    assert codec.check("123456789") == 0x926
    assert codec.approve("Река / 0007", codec.check("Река / 0007")) == "Река / 0007"
    assert codec.approve("Река / 7", codec.check("Река / 0007")) is None
    assert codec.approve(None, 0) is None


def test_same_number_of_bits_and_wrong_reference_rejected(monkeypatch):
    article = "Северная Река рядом с городом. Там 007 и ещё 12 лодок."
    msg = "Река / 007"
    packet = Joint(Book(article)).options(msg)[0]
    writer = object.__new__(codec.CheckedWriter)
    writer.choose = lambda code: code
    packet_with_check = writer.send(packet, msg)
    assert packet_with_check.width == packet.width + 12
    assert packet_with_check.value >> 12 == packet.value
    r = 11
    word = (packet_with_check.value | (0xAC90 << packet_with_check.width)) << r
    layer = SimpleNamespace(r=r, locate=lambda value: (value, False))
    pr = SimpleNamespace(layer=layer, value=lambda: word)
    monkeypatch.setattr(codec, "profile", lambda mode, p: pr)
    monkeypatch.setattr(codec, "_pieces", lambda text: SimpleNamespace(n=40))
    assert codec.inspect(article) == (msg, msg)
    word ^= 1 << r
    assert codec.inspect(article) == (msg, None)
    word ^= 1 << r
    monkeypatch.setattr(Joint, "unpack", lambda self, value: "Лес / 007")
    assert codec.inspect(article) == ("Лес / 007", None)
