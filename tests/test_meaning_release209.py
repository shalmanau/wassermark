"""Checks that the public writer and two independent readers agree."""

import re
import json
from random import Random
from fastapi.testclient import TestClient
from wassermark.meaning_app import app_for
from wassermark.meaning_editor import Editor
from wassermark.meaning_ladder import read16
from wassermark.meaning_unordered import send16
from wassermark.meaning_text import Edit, apply


def natural():
    t = " ".join(
        f"К месту стоянки возвратились {i} участников экспедиции."
        for i in range(25, 115)
    )
    e = [
        Edit(*m.span(), "вернулись", 1, "forms") for m in re.finditer("возвратились", t)
    ]
    # For this sparse alphabet each edit has two nonzero colours. A
    # constant odd marker prevents transmission on the even-only cover.
    return t + " Жители города ждали.", e


def app(tmp_path, monkeypatch):
    folder = tmp_path / "parser"
    folder.mkdir()
    (folder / "russian-syntagrus.udpipe").touch()
    (tmp_path / "graph.json").touch()
    t, e = natural()
    monkeypatch.setattr(
        "wassermark.meaning_native.propose",
        lambda editor, text, **kwargs: {"example": e},
    )
    return t, TestClient(app_for(Editor(tmp_path)), headers={"X-Wassermark": "1"})


def test_separate_stateless_unordered_reader():
    t, e = natural()
    q = send16(t, "00ad", e)
    assert q and apply(t, q.edits) == q.text
    parts = q.text[:-1].split(". ")
    Random(0).shuffle(parts)
    assert read16(". ".join(parts)).message == "00ad"
    for j in range(len(parts)):
        assert read16(". ".join(parts[:j] + parts[j + 1 :])).message == "00ad"


def test_mode_validation(tmp_path, monkeypatch):
    t, c = app(tmp_path, monkeypatch)
    assert 'value="bag16"' in c.get("/").text
    for extra in (
        dict(hex32=True),
        dict(max_bits=16),
        dict(bag16=1),
        dict(proposals="[{}]"),
    ):
        req = dict(text=t, message="abcd", bag16=True)
        req.update(extra)
        assert c.post("/api/hide", json=req).status_code == 400
    assert not c.post("/api/hide", json=dict(text=t, message="123", bag16=True)).json()[
        "ok"
    ]
    p = c.post("/api/hide", json=dict(text=t, message="00AD", bag16=True)).json()
    assert p["ok"] and "message" not in p
    fragments = p["text"].split(". ")
    z = ". ".join(reversed(fragments[:-1])) + "."
    assert (
        c.post("/api/reveal", json=dict(text=z, bag16=True)).json()["message"] == "00ad"
    )


def test_no_source_reader_and_compressed_message(tmp_path, monkeypatch):
    t, c = app(tmp_path, monkeypatch)
    response = c.post(
        "/api/hide",
        json=dict(text=t, message="встретимся завтра"),
        headers={"accept": "application/x-ndjson"},
    )
    packet = json.loads(response.text.splitlines()[-1])
    assert packet["ok"] and "message" not in packet
    assert (
        c.post("/api/reveal", json=dict(text=packet["text"].upper())).json()["message"]
        == "встретимся завтра"
    )


def test_unreachable_marker_parity():
    t, e = natural()
    even = t.rsplit(". ", 1)[0] + "."
    assert send16(even, "00ad", e) is None
