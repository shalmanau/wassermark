import json
from pathlib import Path

from research.landmark214.graph import separated
from research.landmark214.walks import next_parts
from research.mixtures212.probe import materialize
from .isolate import prepared, read, split
from .routes import stable


def fixture(before, after):
    rows = []
    prefix = ""
    for s, t in zip(before, after, strict=True):
        v = dict(text=s, after=t, cost=0, edit=None)
        rows.append(dict(start=len(prefix), values=[v]))
        prefix += s + " "
    doc = dict(rows=rows, text=prefix.strip())
    edges = dict(zip(before, after))
    edges.update((t, t) for t in after)
    return doc, edges.__getitem__


def test_isolated_initial_and_last_unmatched_quote_in_every_mixture():
    before = ["Начало.", "п.", "э.", "Конец."]
    after = ['"Начало.', "П.", "Э.", "Финал."]
    doc, F = fixture(before, after)
    view, groups = prepared(doc, F)
    values = [g[0] for g in stable(view, groups, 16)]
    assert separated(view, values)
    original = read(doc["text"], F)
    for mask in range(16):
        s = materialize(doc, values, mask)
        assert list(split(s)) == [
            after[i] if mask >> i & 1 else before[i] for i in range(4)
        ]
        assert read(s, F) == original
    assert next_parts(" ".join(after)) != after


def test_name_at_start_is_not_silently_granted_a_certificate():
    phrase = "П. Иванов пришёл."
    doc, F = fixture([phrase], [phrase])
    assert next_parts(phrase) != list(split(phrase))
    assert prepared(doc, F)[1] == [[]]


def test_post_hoc_diagnosis_is_distinct_from_the_frozen_result():
    rows = json.loads(Path(__file__).with_name("diagnosis.json").read_bytes())
    assert [r["index"] for r in rows] == list(range(20))
    for row in rows[10:]:
        for t in row["tests"]:
            assert t["present"]
            assert t["reachable"] == 1 << (t["width"] - t["guard"])
    assert not any(t["present"] for t in rows[0]["tests"])
