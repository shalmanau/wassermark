"""Use temporary, independently generated studio keys. No models or service."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import stat

import pytest

from wassermark import entities
from wassermark.event_code import EXTENDED
from wassermark.event_extra import extract
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
from wassermark.live_events import EventChannel, load_studio_key, pack_payload, payload_fields
from wassermark.live_mark import MarkError


@pytest.fixture
def studio(tmp_path):
    return EventChannel(tmp_path)


def test_studio_key_atomic_creation_restart_and_private_storage(tmp_path):
    folder = tmp_path / "private"
    with ThreadPoolExecutor(max_workers=4) as workers:
        keys = list(workers.map(load_studio_key, [folder] * 8))
    assert all(k == keys[0] for k in keys)
    path, = folder.iterdir()
    assert path.suffix == ".wmkey" and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert ExerciseKey.from_bytes(path.read_bytes()) == keys[0]
    assert keys[0].events.q == EXTENDED
    assert load_studio_key(tmp_path / "other") != keys[0]

    before = path.read_bytes()
    a = EventChannel(folder)
    message = a.create("utf8", "парк", "ru")
    b = EventChannel(folder)
    text = message.pop("text")
    assert b.detect(text) == message
    assert b.key == a.key == keys[0]
    assert CompleteExerciseReader(None, b.key).events.detect(text).data == "парк".encode()
    assert path.read_bytes() == before and list(folder.iterdir()) == [path]


def test_broken_key_is_not_replaced_or_followed(tmp_path):
    load_studio_key(tmp_path)
    path, = tmp_path.iterdir()
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        EventChannel(tmp_path)
    path.chmod(0o600)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        load_studio_key(tmp_path)
    assert path.read_bytes() == b"truncated"
    other = tmp_path / "backup"
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(OSError):
        load_studio_key(tmp_path)
    assert other.read_bytes() == b"truncated"


@pytest.mark.parametrize("bits", [8, 16, 64])
def test_decimal_is_exact_fixed_width(bits):
    n = bits // 8
    largest = str(2**bits - 1)
    assert pack_payload("decimal", largest, max_bits=bits) == b"\xff" * n
    assert pack_payload("decimal", "0", max_bits=bits) == bytes(n)
    assert pack_payload("decimal", "00001", max_bits=bits) == bytes(n - 1) + b"\x01"
    assert pack_payload("hex", "00", max_bits=bits) == b"\x00"
    assert pack_payload("binary", "00000001", max_bits=bits) == b"\x01"
    assert pack_payload("utf8", "a" * n, max_bits=bits) == b"a" * n
    assert pack_payload("only", "", max_bits=bits) is None
    for form, value in (("decimal", str(2**bits)), ("utf8", "a"*(n+1)),
                        ("hex", "00"*(n+1)), ("binary", "1"*(bits+8))):
        with pytest.raises(MarkError):
            pack_payload(form, value, max_bits=bits)


@pytest.mark.parametrize("form,value", [
    ("only", " "), ("only", "0"), ("only", None), ("bad", ""), ([], "23"),
    ("utf8", ""), ("utf8", "\t"), ("utf8", "a\nb"), ("utf8", "\u200b"),
    ("utf8", "\ud800"), ("utf8", "\ufeff"), ("utf8", "парки"),
    ("decimal", -1), ("decimal", ""), ("decimal", "-1"), ("decimal", "+1"),
    ("decimal", "1.5"), ("decimal", "0x11"), ("decimal", "١"), ("decimal", "2 "),
    ("decimal", "1\n"), ("decimal", "9"*5000), ("decimal", "0"*24001),
    ("hex", ""), ("hex", "A"), ("hex", "a a "), ("hex", "A0B"), ("hex", "0xff"),
    ("hex", "gg"), ("binary", ""), ("binary", "001"), ("binary", "0101 0101"),
    ("binary", "22222222"), ("binary", "0000000\n"),
])
def test_untrusted_input_is_rejected(form, value):
    with pytest.raises(MarkError, match="[А-Яа-я]"):
        pack_payload(form, value)


def test_width_and_language_checks(studio):
    for width in (0, 7, 24, 32, 63, 64.0, False, None):
        with pytest.raises(MarkError):
            pack_payload("decimal", "1", max_bits=width)
    for value in (b"", b"longbytes", 12, "hello"):
        with pytest.raises(MarkError):
            payload_fields(value)
    with pytest.raises(MarkError):
        studio.create("only", "", "de")
    for text in (None, "z"*24001):
        with pytest.raises(MarkError):
            studio.matches(text)
        with pytest.raises(MarkError):
            studio.detect(text)
    assert not studio.detect("z"*24000)["detected"]


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_every_byte_width_retyped_and_reordered(studio, lang):
    for size in range(1, 9):
        data = bytes(size - 1) + b"\xa5"
        result = studio.create("hex", data.hex().upper(), lang)
        text = result.pop("text")
        assert studio.matches(text)
        assert result == studio.detect(text)
        assert result["count"] == len(extract(text)) == max(2, size)
        assert result["bits"] == 8*size and result["detected"]
        assert result["decimal"] == "165" and result["hex"] == data.hex()
        assert result["utf8"] is None
        assert 0 < result["p"] <= result["nominal"] == .001
        assert result["channel"] == "events"
        assert set(result) == {"channel", "detected", "bits", "decimal", "hex",
                               "utf8", "p", "count", "nominal"}
        lines = text.split(". ")
        reverse = ".\n".join([lines[0], *lines[1:-2][::-1], *lines[-2:]])
        for typed in (reverse, text.upper().replace("Ё", "Е"), text.replace(".", ""),
                      re.sub(r" +", "    ", text)):
            assert studio.matches(typed)
            assert studio.detect(typed) == result


def test_no_numeric_rounding_stdout_or_control_characters(studio):
    for form, value, expected in (
        ("decimal", str(2**64 - 1), b"\xff"*8),
        ("utf8", "парк", "парк".encode()),
        ("utf8", " A ", b" A "),
        ("utf8", "🌎", "🌎".encode()),
        ("binary", "0000000001000001", b"\x00A"),
        ("hex", "0a", b"\n"),
        ("hex", "e2808b", "\u200b".encode()),
        ("decimal", "0", bytes(8)),
    ):
        output = json.loads(json.dumps(studio.create(form, value, "en"), allow_nan=False))
        assert output["bits"] == len(expected)*8
        assert output["decimal"] == str(int.from_bytes(expected, "big"))
        assert output["hex"] == expected.hex()
        assert output["utf8"] == (value if form == "utf8" else None)
        assert not any(type(v) is int and v >= 2**53 for v in output.values())


def test_only_and_abstention_are_distinct(studio):
    marker = studio.create("only", "", "en")
    empty = studio.detect("No order details here.")
    assert marker["detected"] and not empty["detected"]
    assert marker["p"] <= .001 < empty["p"] and empty["count"] == 0
    for d in (marker, empty):
        assert d["bits"] == 0
        assert d["decimal"] is d["hex"] is d["utf8"] is None


@pytest.mark.parametrize("lang,token", [("ru","Москва"), ("en","London")])
def test_auto_before_key_accepts_a_word_edit_in_any_position(studio, lang, token):
    text = studio.create("utf8", "я", lang)["text"]
    for m in re.finditer(r"[^\W\d_]+", text):
        left, right = text[:m.start()], text[m.end():]
        for edited in (left+right, left+token+right, left+token+" "+m[0]+right):
            assert EventChannel.matches(edited)
            hit = studio.detect(edited)
            assert hit["detected"] and hit["utf8"] == "я"


def test_auto_does_not_consume_lists_stories_or_common_texts(studio):
    events = entities.select(studio.key.entities, 16, 2026)
    for lang in ("ru", "en"):
        story = entities.story(events, lang)
        assert not studio.matches(story)
        text = studio.create("utf8", "парк", lang)["text"]
        unframed = ".\n".join(text.split(". ")[1:-2]) + "."
        assert not studio.matches(unframed)
        assert studio.detect(unframed)["utf8"] == "парк"
    assert not studio.matches("The customer orders a book at a shop and collects the parcels.")
    assert not studio.matches("Отдел выдачи заказов. Не перепутать посылки и покупки.")
    assert not studio.matches("Заказов " * 100 + "Иван из Москвы. Анна из Рима.")
    assert not studio.matches("\n".join(f"{i}. Visit London or Paris." for i in range(1, 9)))


def test_creation_never_echoes_a_failed_readback(studio, monkeypatch):
    for result in (dict(detected=False), dict(detected=True, bits=8, hex="00"),
                   dict(detected=True, bits=16, hex="01")):
        monkeypatch.setattr(studio, "detect", lambda text: result)
        with pytest.raises(MarkError):
            studio.create("hex", "0000", "ru")
