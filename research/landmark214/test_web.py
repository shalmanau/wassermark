from pathlib import Path
import json
from fastapi.testclient import TestClient
from wassermark.meaning_app import app_for, response
from research.landmark214 import web

HEADERS = {"X-Wassermark": "1"}
CHUNK = "Много разных слов в одном предложении из энциклопедии."


class Dummy:
    path = Path(".")


def test_opt_in_and_validation(monkeypatch):
    monkeypatch.setattr("wassermark.meaning_native.ready", lambda p: True)
    client = TestClient(app_for(Dummy()))
    assert 'value="orbit"' not in client.get("/").text
    assert (
        client.post("/api/orbit", json={"text": CHUNK}, headers=HEADERS).status_code
        == 404
    )
    client = TestClient(app_for(Dummy(), orbit=(Path("."), Path("."))))
    assert 'value="orbit"' in client.get("/").text
    for extra in (
        {"message": "1"},
        {"message": "0g"},
        {"message": "0e", "short": True},
        {"model": 12},
        {"message": None},
        {"message": True},
        {"protocol": "orbit16", "message": "10"},
        {"protocol": "unknown", "message": "00"},
        {"protocol": "orbitfix", "message": "aaaa"},
        {"proposals": "h"},
    ):
        assert not client.post(
            "/api/orbit", json=dict(text=CHUNK, **extra), headers=HEADERS
        ).json()["ok"]
    assert client.post("/api/orbit", json=dict(text=CHUNK)).status_code == 403
    assert not client.post(
        "/api/orbit", json=dict(text=CHUNK * 400), headers=HEADERS
    ).json()["ok"]


def test_stream(monkeypatch):
    monkeypatch.setattr("wassermark.meaning_native.ready", lambda p: True)
    client = TestClient(app_for(Dummy(), orbit=(Path("."), Path("."))))

    def process(writer, model, tok, text, message, stop, stage, protocol):
        assert message is None and text == CHUNK
        return response("готово", True, message="0f")

    monkeypatch.setattr(web, "process", process)
    result = client.post(
        "/api/orbit",
        json=dict(text=CHUNK),
        headers={**HEADERS, "accept": "application/x-ndjson"},
    )
    items = [json.loads(line) for line in result.text.splitlines()]
    assert items[-1].get("message") == "0f", items[-1]


def test_new_formats(monkeypatch):
    monkeypatch.setattr("wassermark.meaning_native.ready", lambda p: True)
    client = TestClient(app_for(Dummy(), orbit=(Path("."), Path("."))))

    def process(writer, model, tok, text, message, stop, stage, protocol):
        assert message == ("0001" if protocol == "orbit16" else "ff")
        return response("ok", True, code=protocol)

    monkeypatch.setattr(web, "process", process)
    for fmt, m in [("orbit16", "0001"), ("orbitfix", "ff")]:
        result = client.post(
            "/api/orbit",
            json=dict(text=CHUNK, message=m, protocol=fmt),
            headers=HEADERS,
        )
        assert result.json()["code"] == fmt


def test_shortened_receipt_is_allowed(monkeypatch):
    monkeypatch.setattr("wassermark.meaning_native.ready", lambda p: True)
    client = TestClient(app_for(Dummy(), orbit=(Path("."), Path("."))))
    monkeypatch.setattr(web, "process", lambda *a: response("ok", True, message="b4"))
    assert (
        client.post("/api/orbit", json={"text": "Глава 325."}, headers=HEADERS).json()[
            "message"
        ]
        == "b4"
    )
    assert not client.post(
        "/api/orbit", json={"text": "Глава 325.", "message": "b4"}, headers=HEADERS
    ).json()["ok"]
    assert not client.post("/api/orbit", json={"text": "..."}, headers=HEADERS).json()[
        "ok"
    ]
