"""Exercise the three checked formats with a deterministic sentence rewrite."""

from dataclasses import asdict

from research.density221.code import deliver, read
from research.landmark214.graph import Multi
from research.landmark214.live import transform
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import Edit

from .transport import recover, transmit


def forward(sentence):
    return sentence.replace("Номер", "Пункт")


def article():
    rows = []
    text = ""
    for i in range(48):
        source = f"Номер {i} первый."
        variant = f"Номер {i} второй."
        start = len(text) + source.index("первый")
        edit = Edit(start, start + len("первый"), "второй", 1, "test")
        values = [
            dict(text=source, after=forward(source), cost=0, edit=None),
            dict(text=variant, after=forward(variant), cost=1, edit=asdict(edit)),
        ]
        rows.append(dict(start=len(text), values=values))
        text += source + " "
    return dict(text=text, rows=rows)


def receipts(marked):
    mixed = transform(marked, forward, "mixed")
    full = transform(marked, forward, "all")
    assert 0 < mixed.count("Пункт ") < full.count("Пункт ") == 48
    return marked, mixed, full


def test_checked_payloads_with_fresh_readers():
    doc = article()
    for bits, payload in ((8, 0x68), (16, 0x6869)):
        marked, info = deliver(doc, Multi(forward, 9), bits, payload)
        assert marked and marked != doc["text"]
        assert info["count"] == 1 << bits
        for text in receipts(marked):
            assert read(text, Multi(forward, 9), bits) == payload


def test_checked_repair_after_each_visible_sentence_deletion():
    doc = article()
    marked, _ = transmit(doc, forward, 0x68)
    assert marked and marked != doc["text"]
    tested = 0
    for text in receipts(marked):
        assert recover(text, forward) == 0x68
        spans = list(sentences(text))
        parts = [s for _, s in spans]
        assert len(parts) == 48
        for i, (start, sentence) in enumerate(spans):
            damaged = text[:start] + text[start + len(sentence) :]
            assert [s for _, s in sentences(damaged)] == parts[:i] + parts[i + 1 :]
            assert recover(damaged, forward) == 0x68
            tested += 1
    assert tested == 144
