import pytest

from wassermark.meaning_text import CannotWrite

from . import transfer
from .test_codec import fixture


def test_replayable_combined_sender_and_reader(monkeypatch):
    text, bank = fixture()
    packet = transfer.send16(text, "00ad", bank)
    assert packet and packet.width == 41
    assert transfer.read16(packet.text).message == "00ad"
    monkeypatch.setattr(transfer, "strong", lambda *args: None)
    lower = transfer.send16(text, "00ad", bank)
    assert lower and lower.width in (32, 39)
    assert transfer.read16(lower.text).message == "00ad"


def test_invalid_and_empty_combined():
    assert transfer.send16("", "f410", []) is None
    with pytest.raises(CannotWrite):
        transfer.send16("Слова.", "Message", [])
