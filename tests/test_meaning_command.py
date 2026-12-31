"""The production studio with a local subprocess and synthetic rewrites."""
import json
import os
import runpy
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient

from wassermark import meaning_app, meaning_bag, meaning_provider as provider
from wassermark.meaning_command import CommandEditor, write_from_proposals
from wassermark.meaning_protocol import Conflict, Found
from wassermark.meaning_text import CannotWrite

HEADERS = {"X-Wassermark": "1"}
STREAM = {"Accept": "application/x-ndjson"}


def document(n):
    source = "".join(f"A{i} b{i} c{i}.\n" for i in range(n))
    edits = [{"old": f"b{i}", "new": f"d{i}"} for i in range(n)]
    return source, json.dumps(edits).encode()


def editor(tmp_path, raw):
    answer, received = tmp_path / "answer", tmp_path / "received"
    answer.write_bytes(raw)
    program = """
import os, sys
from pathlib import Path
assert sys.argv[3:] == ['--model', '$HOME;*']
assert 'TEST_PRIVATE' not in os.environ
assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'
Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())
print('private-log', file=sys.stderr)
sys.stdout.buffer.write(Path(sys.argv[2]).read_bytes())
"""
    return [sys.executable, "-c", program, str(received), str(answer), "--model", "$HOME;*"]


def test_module_launch_sends_only_prompt_and_streams_then_reads_without_editor(monkeypatch, tmp_path):
    source, raw = document(96)
    command = editor(tmp_path, raw)
    received = tmp_path / "received"
    message = "ЖЯ"
    monkeypatch.setenv("TEST_PRIVATE", message)
    started, progress = [], []
    original = CommandEditor.hide

    def inspect(self, *args, **kwargs):
        progress.append(callable(kwargs.get("progress")))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CommandEditor, "hide", inspect)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append((app, kw)))
    monkeypatch.setattr(sys, "argv", ["meaning_app", "--host", "127.0.0.1", "--port", "4781",
                                     "--editor-timeout", "10", "--editor-command", *command])
    monkeypatch.delitem(sys.modules, "wassermark.meaning_app", raising=False)
    runpy.run_module("wassermark.meaning_app", run_name="__main__")
    (app, options), = started
    assert (options["host"], options["port"], options["access_log"]) == ("127.0.0.1", 4781, False)
    payload = dict(text=source, message=message)
    with TestClient(app, headers=HEADERS) as client:
        for key in ("command", "editor-command", "editor_command", "editor_timeout", "timeout", "argv"):
            assert client.post("/api/hide", json={**payload, key: command}).status_code == 400
        for invalid in (dict(text=source + "\u200b"), dict(text="«" + source),
                        dict(message=""), dict(message="Х" * 49), dict(short=True)):
            assert not client.post("/api/hide", json={**payload, **invalid}).json()["ok"]
        assert not received.exists()
        progress.clear()
        reply = client.post("/api/hide", headers=STREAM, json=payload)
        assert reply.status_code == 200 and reply.headers["content-type"].startswith("application/x-ndjson")
        *events, packet = map(json.loads, reply.text.splitlines())
        assert events and all(set(e) == {"pending"} for e in events)
        assert progress == [True]
        assert received.read_bytes() == provider.prompt(source).encode()
        assert message.encode() not in received.read_bytes() and message not in reply.text
        assert "private-log" not in reply.text and "message" not in packet
        assert packet["ok"] and not packet["short"] and packet["text"] != source
        received.unlink()
        (tmp_path / "answer").unlink()
        got = client.post("/api/reveal", json={"text": packet["text"]}).json()
        assert got["ok"] and got["message"] == message and not got["corrected"]
        assert not received.exists()


@pytest.mark.parametrize("args", [
    [], ["--editor-command"], ["--models", "none", "--editor-command", "exe"],
    ["--editor-timeout", "5", "--models", "none"],
    *[["--editor-timeout", n, "--editor-command", "exe"] for n in ("0", "121", "nan", "inf")],
])
def test_bad_launch_is_rejected(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["meaning_app", *args])
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: pytest.fail("invalid options accepted"))
    with pytest.raises(SystemExit) as exc:
        meaning_app.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(("size", "profile"), [(44, "E1"), (60, "E2"), (89, "E3")])
def test_auto_protection_and_blind_read_after_word_changes(size, profile):
    pytest.importorskip("bchlib")
    source, raw = document(size)
    marked = write_from_proposals(source, "щ", raw)
    assert marked.protected and provider.read(marked.text) == Found("щ", profile)
    seq = marked.text.split()
    count = int(profile[-1])
    seq[:count] = ["другое"] * count
    assert provider.read(" ".join(seq)).message == "щ"


def test_failed_protection_retries_lighter_profiles_then_strict(monkeypatch):
    pytest.importorskip("bchlib")
    source, raw = document(89)
    original, tried = provider.Proposals.write, []

    def fail_protection(self, message, *, protect_words=0, **kwargs):
        tried.append(protect_words)
        if protect_words:
            raise provider.Refusal("Недостаточно вариантов.")
        return original(self, message, **kwargs)

    monkeypatch.setattr(provider.Proposals, "write", fail_protection)
    marked = write_from_proposals(source, "щ", raw)
    assert tried == [3, 2, 1, 0]
    assert provider.read(marked.text).message == "щ"


def test_no_bchlib_and_strict_priority_even_when_short_requested(monkeypatch):
    monkeypatch.setattr(meaning_bag, "codecs", lambda: ())
    source, raw = document(44)
    full = provider.proposals(source, raw).write("щ")
    assert write_from_proposals(source, "щ", raw, short=True) == full
    assert provider.read(full.text) == Found("щ", "A")


def test_tentative_requires_explicit_request_and_never_promotes_on_reveal(tmp_path):
    source, raw = document(15)
    payload = dict(text=source, message="щ")
    with TestClient(meaning_app.app_for(CommandEditor(editor(tmp_path, raw))), headers=HEADERS) as client:
        strict = client.post("/api/hide", json=payload).json()
        assert not strict["ok"] and "text" not in strict
        packet = client.post("/api/hide", json=dict(payload, short=True)).json()
        assert packet["ok"] and packet["short"] and not packet["protected"]
        read = client.post("/api/reveal", json={"text": packet["text"]}).json()
        assert not read["ok"] and read["possible"] == "щ" and "message" not in read
    with pytest.raises(provider.Refusal):
        provider.read(packet["text"])


@pytest.mark.parametrize("bad", [None, Conflict(("щ", "h")), Found("h", "C"),
                                  Found("щ", "C", True), Found("щ", "A")])
def test_short_still_verifies_combined_reader(monkeypatch, bad):
    source, raw = document(15)
    monkeypatch.setattr(meaning_bag, "read", lambda text: bad)
    with pytest.raises(CannotWrite, match="проверку записи"):
        write_from_proposals(source, "щ", raw, short=True)


@pytest.mark.parametrize(("code", "reason"), [
    ("print('private-output')", "JSON"),
    ("print('[]')", "не предложил"),
    ("print('[{}]')", "не прошла"),
    ("print('x' * 1100000)", "1 МиБ"),
    ("raise RuntimeError('private-output')", "ошибкой"),
    ("import time; time.sleep(10)", "время"),
])
def test_process_errors_are_bounded_and_do_not_echo_data(code, reason):
    program = "import sys; print('private-log', file=sys.stderr); " + code
    writer = CommandEditor([sys.executable, "-c", program], timeout=0.1 if reason == "время" else 10)
    with TestClient(meaning_app.app_for(writer), headers=HEADERS) as client:
        response = client.post("/api/hide", json={"text": document(24)[0], "message": "ЖЯ"})
    assert response.status_code == 200
    assert not response.json()["ok"] and reason in response.json()["detail"]
    assert all(value not in response.text for value in ("private-", "ЖЯ", "A0", "Traceback", "text"))


def test_server_rechecks_even_after_a_successful_provider_read(monkeypatch, tmp_path):
    source, raw = document(44)
    writer = CommandEditor(editor(tmp_path, raw))
    monkeypatch.setattr(meaning_app, "read", lambda text: Found("h", "E1"))
    with TestClient(meaning_app.app_for(writer), headers=HEADERS) as client:
        reply = client.post("/api/hide", json={"text": source, "message": "щ"}).json()
    assert not reply["ok"] and "text" not in reply and "чтения" in reply["detail"]


def test_stream_cancellation_reaps_a_silent_process(tmp_path):
    marker = tmp_path / "pid"
    program = """
import os, sys, time
from pathlib import Path
sys.stdin.buffer.read()
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
"""
    writer = CommandEditor([sys.executable, "-c", program, str(marker)], timeout=10)

    def disconnect(stage):
        if marker.exists():
            raise CannotWrite("Запрос прерван.")

    with pytest.raises(CannotWrite, match="Запрос прерван"):
        writer.hide(document(30)[0], "щ", progress=disconnect)
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)
