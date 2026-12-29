"""Independent-reader checks on a deliberately high-capacity, fictional paragraph."""
import re
import pytest
pytest.importorskip("pydantic", minversion="2")

from wassermark.live_mark import MarkError
from wassermark.live_prose import EXAMPLE, Paragraph
from wassermark.live_tools import Detect, Encode, LiveTools
from wassermark.prose_variants import collect, apply


def _tools():
    tools = LiveTools.__new__(LiveTools)
    tools.paragraph = Paragraph(bytes(range(32)))
    return tools


@pytest.mark.parametrize("fmt,value,output", [
    ("utf8", "hu", "6875"), ("only", "", None), ("utf8", "д", "d0b4"),
    ("binary", "00000000", "00"), ("hex", "0000", "0000"), ("decimal", "42", "2a"),
])
def test_unannotated_input_and_separate_auto_reader(fmt, value, output):
    request = Encode(profile="prose", source=EXAMPLE, format=fmt, value=value)
    tools = _tools()
    report = tools.capacity(request)
    assert report["fits"]
    answer = tools.encode(request)
    assert answer["channel"] == answer["reader"] == "prose" and answer["hex"] == output
    text = answer["text"]
    assert re.findall(r"\d+", EXAMPLE) == re.findall(r"\d+", text)
    assert set(text) <= set(EXAMPLE + "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
    assert len(text.split(".")) == len(EXAMPLE.split("."))
    assert text.count("Мария") == EXAMPLE.count("Мария")
    assert len(answer["changes"]) == sum(x.current != y.current for x, y in zip(collect(text), collect(EXAMPLE), strict=True))
    for kind in ("auto", "prose"):
        read = _tools().detect(None, Detect(text=text, kind=kind))
        assert read["detected"] and read["hex"] == output
        assert read["p"] <= .001


def test_supported_replacement_and_no_format_channel():
    tools = _tools()
    answer = tools.encode(Encode(profile="prose", source=EXAMPLE, format="utf8", value="hu"))
    assert answer["protected"]
    text = answer["text"]
    slots = collect(text)
    for i, slot in enumerate(slots):
        digits = [c.current for c in slots]
        digits[i] = (slot.current+1) % len(slot.variants)
        changed = apply(text, digits)
        found = _tools().detect(None, Detect(text=changed))
        assert found["detected"] and found["corrected"] and found["utf8"] == "hu"
    # No field other than the retyped string is supplied.
    retyped = text.replace(". ", ".\n")
    assert _tools().detect(None, Detect(text=retyped))["utf8"] == "hu"


def test_abstain_without_converting_a_short_source_into_a_list():
    req = Encode(profile="prose", format="utf8", value="hu", source="В 2018 году Анна вернулась домой.")
    tools = _tools()
    info = tools.capacity(req)
    assert not info["fits"] and not info["marker"]
    with pytest.raises(MarkError) as err:
        tools.encode(req)
    assert "строк" not in str(err.value)
    for spec in (dict(profile="order"), dict(demo=True), dict(source="  ")):
        with pytest.raises(MarkError):
            tools.capacity(req.model_copy(update=spec))
    with pytest.raises(MarkError):
        tools.encode(req.model_copy(update=dict(demo=True)))


def test_agreed_payload_does_not_make_a_detection_claim():
    body = ".".join(EXAMPLE.split(".")[:5])+"."
    request = Encode(profile="prose", source=body, format="utf8", value="hu")
    cap = _tools().capacity(request)
    assert not cap["fits"] and cap["known"] == "latin2"
    assert "hex" not in cap and "text" not in cap
    answer = _tools().encode(request.model_copy(update={"profile":"prose_known"}))
    assert answer["decoded"] and not answer["detected"] and answer["p"] is None
    read = _tools().detect(None, Detect(text=answer["text"], kind="prose_known", example="latin2"))
    assert not read["detected"] and read["decoded"] and read["utf8"] == "hu"
    with pytest.raises(MarkError):
        _tools().detect(None, Detect(text=answer["text"], kind="prose_known"))


def test_index_requires_a_specific_request_and_is_not_a_prose_claim():
    pytest.importorskip("pymorphy3")
    body = ".".join(EXAMPLE.split(".")[:6])+"."
    request = Encode(profile="prose", source=body, format="utf8", value="hu")
    info = _tools().capacity(request)
    assert not info["fits"] and 4 <= info["index_words"] <= 7
    with pytest.raises(MarkError):
        _tools().encode(request)
    answer = _tools().encode(request.model_copy(update={"profile":"index"}))
    assert answer["text"].startswith(body + "\n\nСлова из текста")
    assert answer["reader"] == "index"
    for method in ("auto", "index"):
        out = _tools().detect(None, Detect(text=answer["text"], kind=method))
        assert out["detected"] and out["utf8"] == "hu" and out["channel"] == "index"
    assert not _tools().detect(None, Detect(text=body, kind="index"))["detected"]
