"""Protect exact ranges in the original while recording the same payload again."""
import json
import re

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from wassermark import meaning_native as native
from wassermark.meaning_app import app_for
from wassermark.meaning_editor import Editor
from wassermark.meaning_text import Edit

SOURCE = "🌿 " + " ".join(
    f"Участник номер {i} представил результаты исследования." for i in range(90)
)


def proposals():
    return [Edit(*m.span(), "показал") for m in re.finditer("представил", SOURCE)]


@pytest.fixture
def local(tmp_path, monkeypatch):
    (tmp_path / "parser").mkdir()
    (tmp_path / "parser" / "russian-syntagrus.udpipe").touch()
    (tmp_path / "graph.json").write_text("{}")
    monkeypatch.setattr(native, "propose", lambda editor, t, **kw: {"bank": proposals()})
    return TestClient(app_for(Editor(tmp_path)), headers={"X-Wassermark": "1"})


@pytest.mark.parametrize("stream", [False, True])
def test_user_exclusion_preserves_scalar_offsets_and_payload(local, stream):
    data = {"text": SOURCE, "message": "00c09ef4", "hex32": True}
    original = local.post("/api/hide", json=data).json()
    assert original["ok"] and original["canKeep"]
    lock = original["changes"][0][:2]
    headers = {"Accept": "application/x-ndjson"} if stream else {}
    raw = local.post("/api/hide", json=dict(data, preserve=[lock]), headers=headers)
    retry = json.loads(raw.text.splitlines()[-1])
    assert retry["ok"] and retry["canKeep"] and retry["text"] != original["text"]
    assert all(j <= lock[0] or i >= lock[1] for i, j, _ in retry["changes"])
    assert "message" not in retry and "preserve" not in retry
    got = local.post("/api/reveal", json={"text": retry["text"]}).json()
    assert got["ok"] and got["message"] == data["message"]
    impossible = local.post("/api/hide", json=dict(data, preserve=[[0, len(SOURCE)]])).json()
    assert not impossible["ok"] and "text" not in impossible


@pytest.mark.parametrize("bad", [
    None, "1:3", {}, [], [1], [[1]], [[True, 5]], [[2, 1]], [[1, 1]],
    [[-1, 11]], [[1, len(SOURCE) + 1]], [[0, 3], [1, 2]], [[i, i + 1] for i in range(97)],
])
def test_exclusion_bounds_and_protocol(local, bad):
    data = dict(text=SOURCE, message="test", preserve=bad)
    assert local.post("/api/hide", json=data).status_code == 400
    assert local.post("/api/reveal", json=dict(text=SOURCE, preserve=bad)).status_code == 400


def test_overlaps_include_compound_edits():
    ops = [Edit(a, b, "тест") for a, b in ((2, 5), (5, 6), (0, 10), (6, 9))]
    assert native.outside(ops, [(5, 6)]) == (ops[0], ops[3])
    assert native.outside(ops, [(0, 2), (5, 9)]) == (ops[0],)


def test_veto_interword_insertion_regardless_of_which_side_supplied_it():
    doc = "Более 4000 человек."
    lhs = Edit(0, 5, "Более чем")
    rhs = Edit(6, 10, "чем 4000")
    other = Edit(11, 18, "участников")
    for e in (lhs, rhs):
        assert native.outside([lhs, rhs, other], [(e.start, e.end)], text=doc) == (other,)
