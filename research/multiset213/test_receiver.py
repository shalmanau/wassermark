"""The isolated reader has no model, original text, bank or project imports."""

from io import BytesIO
from random import Random
import subprocess
import sys
from zipfile import ZipFile

import pytest

from wassermark.meaning_ladder import Unordered
from wassermark.meaning_rank import features
from wassermark.meaning_text import _pieces

from .pack_reader import FORMATS, archive, parameters
from .receiver import colours, decode, read16
from .test_codec import fixture
from .third_dev import T, read16 as reference, strong


@pytest.mark.parametrize("name", FORMATS)
def test_independent_decoder(name):
    profile = FORMATS[name]
    public = parameters(profile)
    rng = Random(213)
    text = "Ёлка... Ёж. 2026! Окрестности Моря… сто лет назад? Весной весной"
    expected = [s % profile.q for s in Unordered(_pieces(text)).symbols()]
    assert list(colours(text, public, features)) == expected
    assert read16("", public, features) is None
    for size in range(len(public["masks"])):
        for _ in range(3):
            data = rng.getrandbits(16)
            value = data << profile.checks
            for x in rng.sample(range(1, profile.q), size):
                value ^= profile.columns[x]
            assert decode(value, public) == (format(data, "04x"), size)
    for _ in range(10):
        value = rng.getrandbits(profile.checks + 18)
        if profile == T:
            from .triple import read_value

            got = read_value(value)
        else:
            got = profile.correct(value)
        expected = (format(got.data & 0xFFFF, "04x"), got.changed) if got else None
        assert decode(value, public) == expected


def test_isolated_zip_reads_split_prose(tmp_path):
    text, bank = fixture()
    packet = strong(text, "00ad", T.geometry(text, bank))
    fragments = packet.text[:-1].split(". ")[::-1]
    fragments[1] = fragments[1].replace(" ", ". ", 1)
    received = ". ".join(fragments)
    assert reference(received).message == "00ad"
    blob = archive("T")
    assert blob == archive("T")
    with ZipFile(BytesIO(blob)) as packed:
        assert set(packed.namelist()) == {"__main__.py", "profile213.py"}
    path = tmp_path / "read.pyz"
    path.write_bytes(blob)
    result = subprocess.run(
        [sys.executable, "-IS", str(path)], cwd=tmp_path,
        input=received.encode(), capture_output=True, check=True,
    )
    assert result.stdout == b"00ad\n"
