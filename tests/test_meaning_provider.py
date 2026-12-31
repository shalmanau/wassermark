"""Synthetic tokens, a stand-in editor and the production blind reader."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.prose_editor import run_editor
from wassermark import meaning_boundary, meaning_protocol as protocol, meaning_provider as provider
from wassermark.meaning_text import Edit, apply

ROOT = Path(__file__).resolve().parents[1]


def parse(text, *rows):
    return provider.proposals(text, json.dumps(rows).encode())


def document():
    source = "".join(f"A{i} b{i} c{i}.\r\n" for i in range(39))
    rows = [{"old": f"b{i}", "new": f"d{i}"} for i in range(39)]
    return source, rows


def test_exact_whole_word_occurrences_include_overlaps_and_require_disambiguation():
    source = "x x x. xx x_a x-y."
    pair = {"old": "x x", "new": "z"}
    assert not parse(source, pair).edits
    for bad in (None, True, 0, -1, 3, 1.0, "2"):
        assert not parse(source, dict(pair, occurrence=bad)).edits
    matches = parse(source, dict(pair, occurrence=2), dict(pair, occurrence=1))
    assert [(e.start, e.end) for e in matches.edits] == [(2, 5), (0, 3)]
    assert not parse(source, {"old": "x", "new": "z", "occurrence": 4}).edits
    assert not parse(source, {"old": "X X", "new": "z"}).edits
    mixed = parse(source, dict(pair, occurrence=1), pair, dict(pair, occurrence=2))
    assert [e.start for e in mixed.edits] == [0, 2]


def test_positional_and_pair_formats_agree_on_codepoint_offsets_and_deduplicate():
    source = "🌐 А б в."
    pos = {"start": 4, "end": 5, "text": "г", "cost": 2, "kind": "model"}
    short = {"old": "б", "new": "г", "cost": 1.25}
    pairs = parse(source, pos, {"old": "б", "new": "д"}, short, pos)
    assert pairs.total == 4
    assert pairs.edits == (Edit(4, 5, "г", 1.25, "model"), Edit(4, 5, "д", 1, "model"))
    for invalid in [dict(pos, start=True), dict(pos, end=5.0), dict(pos, start=-1),
                    dict(pos, end=10), dict(pos, kind="fusion-join"), dict(pos, old="б")]:
        assert not parse(source, invalid).edits


@pytest.mark.parametrize("raw", [
    b"{}", b"null", b"[] []", b"\xff", b"\x60\x60\x60json\n[]\n\x60\x60\x60", b"[NaN]",
    b'[{"old":"a","old":"b","new":"c"}]', b"["*50000+b"]"*50000,
    json.dumps([{}]*(provider.MAX_EDITS+1)).encode(), b" "*(provider.MAX_RESPONSE+1),
], ids=["object", "null", "trailing", "encoding", "fences", "nan", "duplicate", "depth", "count", "bytes"])
def test_bad_json_and_resource_limits(raw):
    with pytest.raises(provider.InvalidInput):
        provider.proposals("a b.", raw)


def test_bad_items_are_discarded_without_interpreting_their_fields():
    good = {"old": "a", "new": "b"}
    bad = [None, 42, [], "a", {}, {"command": []}, dict(good, extra="x"),
           dict(good, old=None), dict(good, new=["c"]), dict(good, new="\ud800")]
    bad.extend(dict(good, cost=n) for n in (False, None, "1", 0.99, 3.1, [], {}))
    parsed = parse("a.", *bad, good)
    assert parsed.total == len(bad)+1 and parsed.edits == (Edit(0, 1, "b", 1, "model"),)
    assert not provider.proposals("a.", b'[{"old":"a","new":"b","cost":1e999}]').edits


def test_only_printable_word_changes_within_sentence_and_paragraph():
    for new in ("", "b!", " b", "b. c", "b… c", "b? c", "b  c", "b (c", "б в г д е ж з", "b"*513):
        assert not parse("a.", {"old": "a", "new": new}).edits
    for gap in ("\r", "\t", "\n", "\x00", "\u00ad", "\u00a0", "\u202e", "\u200b",
                "\u200d", "\u034f", "\ufe0f", "\u3164", "\u2800"):
        assert not parse("a.", {"old": "a", "new": f"b{gap}c"}).edits
    for old in ("a. b", "a\nb", "a! b"):
        assert not parse(old, {"old": old, "new": "c d"}).edits
    assert not parse("ёж, а", {"old": "ёж, а", "new": "ЕЖ а"}).edits
    assert not parse("А:\nб в.", {"old": "б", "new": "г"}).edits
    assert parse("a\u00a0b", {"old": "a\u00a0b", "new": "c\u00a0b"}).edits


def test_numbers_and_quoted_material_are_preserved_even_if_a_span_is_inside_a_quote():
    old = "a 12 300 b 3:1 c"
    for new in ("x 12 301 b 3:1 c", "x 12 300 b 3/1 c", "x 3:1 b 12 300 c", "x 12 300 b c"):
        assert not parse(old, {"old": old, "new": new}).edits
    assert parse(old, {"old": old, "new": "x 12 300 b 3:1 c"}).edits
    for mark in ("«x „y“ z»", '"x y z"', "“x y z”", "'x y z'"):
        text = f"a {mark} b"
        assert not parse(text, {"old": "y", "new": "c"},
                         {"old": text, "new": text.replace("y", "c")},
                         {"old": text, "new": "a b"}).edits
        assert parse(text, {"old": text, "new": f"c {mark} d"}).edits
    with pytest.raises(provider.InvalidInput):
        provider.prompt("a «b")


def test_blind_read_needs_only_output():
    source, rows = document()
    choices = parse(source, *rows)
    packet = choices.write("щ")
    assert packet.text == apply(source, packet.edits) != source
    assert packet.text.count("\r\n") == source.count("\r\n")
    assert provider.read(packet.text) == protocol.Found("щ", "A")
    assert provider.read(packet.text.upper()).message == "щ"
    with pytest.raises(provider.Refusal):
        parse(source, rows[0]).write("щ")
    for message in ("", " ", "я"*49, "x\x00"):
        with pytest.raises(provider.InvalidInput):
            choices.write(message)


def test_boundary_search_runs_only_after_both_standard_attempts(monkeypatch):
    source, rows = document()
    choices = parse(source, *rows)
    calls = []
    actual = meaning_boundary.plan

    def fallback(*args, protect):
        calls.append(protect)
        if not protect:
            return actual(*args, protect=False)

    monkeypatch.setattr(meaning_boundary, "plan", fallback)
    assert choices.write("щ").protected
    assert not calls
    monkeypatch.setattr(protocol, "protected", lambda *args: calls.append("protected"))
    monkeypatch.setattr(protocol, "choose", lambda *args: calls.append("choose"))
    packet = choices.write("щ")
    assert calls == ["protected", "choose", True, False]
    assert provider.read(packet.text) == protocol.Found("щ", "B")


@pytest.mark.parametrize("result", [
    None, protocol.Conflict(("щ", "ь")), protocol.Found("щ", "C"),
    protocol.Found("ь", "A"), protocol.Found("щ", "A", True), protocol.Found("щ", "B"),
])
def test_writer_rejects_failed_or_inconsistent_blind_checks(monkeypatch, result):
    source, rows = document()
    choices = parse(source, *rows)
    monkeypatch.setattr(protocol, "read", lambda text: result)
    with pytest.raises(provider.Refusal):
        choices.write("щ")
    if not isinstance(result, protocol.Found) or result.tentative:
        with pytest.raises(provider.Refusal):
            provider.read(source)


def cli(*args, data=b""):
    return subprocess.run(
        [sys.executable, ROOT/"scripts/prose_editor.py", *args], input=data, capture_output=True,
        env={"PYTHONPATH": str(ROOT/"src"), "OPENBLAS_NUM_THREADS": "1", "TEST_PRIVATE": "private"},
        timeout=30,
    )


def test_local_editor_gets_exact_prompt_without_message_and_is_optional_on_read(tmp_path):
    source, rows = document()
    message = "ξ".encode()
    prompt = cli("prompt", "-", data=source.encode())
    assert prompt.returncode == 0 and not prompt.stderr and message not in prompt.stdout
    assert json.loads(prompt.stdout.splitlines()[-1]) == {"source": source}
    raw = tmp_path/"edits.json"
    raw.write_text(json.dumps(rows))
    hidden = tmp_path/"private"
    hidden.write_bytes(message)
    captured, marked = tmp_path/"request", tmp_path/"out"
    model = """
import os, sys
from pathlib import Path
assert len(sys.argv) == 4 and sys.argv[3] == "$HOME;*" and "TEST_PRIVATE" not in os.environ
Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())
print("discard me", file=sys.stderr)
sys.stdout.buffer.write(Path(sys.argv[2]).read_bytes())
"""
    sent = cli("write", "-", "--message-file", hidden, "-o", marked, "--command",
               sys.executable, "-c", model, captured, raw, "$HOME;*", data=source.encode())
    assert sent.returncode == 0 and not sent.stdout and b"discard me" not in sent.stderr
    assert captured.read_bytes() == prompt.stdout and message not in sent.stderr + marked.read_bytes()
    if os.name == "posix":
        assert marked.stat().st_mode & 0o077 == 0
    captured.write_bytes(source.encode())
    manual = cli("write", captured, "--message-file", "-", "--proposals", raw, data=message)
    assert manual.returncode == 0 and manual.stdout == marked.read_bytes()
    for f in (raw, hidden, captured, marked):
        f.unlink()
    got = cli("read", "-", data=manual.stdout)
    assert got.returncode == 0 and got.stdout == message and message not in got.stderr


def test_refusals_do_not_create_output_or_print_input(tmp_path):
    text = tmp_path/"source"
    text.write_text("a b.")
    raw = tmp_path/"proposals"
    raw.write_text("[]")
    output = tmp_path/"out"
    args = ("write", text, "--message-file", "-", "--proposals", raw, "-o", output)
    failed = cli(*args, data=b"private")
    assert failed.returncode == 1 and not failed.stdout and b"private" not in failed.stderr
    raw.write_text('{"command":["private"]}')
    failed = cli(*args, data=b"private")
    assert failed.returncode == 2 and b"private" not in failed.stderr and not output.exists()
    assert cli("write", "-", "--message-file", "-", "--proposals", raw).returncode == 2
    assert cli("prompt", text, "-o", text).returncode == 2 and text.read_text() == "a b."
    assert cli("write", text, "--message-file", text, "--proposals", raw).returncode == 2
    mistyped = cli(*args, "--message", "private")
    assert mistyped.returncode == 2 and b"private" not in mistyped.stdout + mistyped.stderr


@pytest.mark.parametrize(("code", "timeout", "reason"), [
    ("import time; time.sleep(10)", 0.1, "время"),
    ("print('x' * 2000000)", 5, "1 МиБ"),
    ("import sys; sys.exit(3)", 5, "ошибкой"),
    ("", float("nan"), "таймаут"),
])
def test_editor_failures_are_bounded(code, timeout, reason):
    with pytest.raises(provider.InvalidInput, match=reason):
        asyncio.run(run_editor([sys.executable, "-c", code], "a"*300000, timeout))


def test_genitive_apostrophe_does_not_open_a_quote():
    for apostrophe in ("'", "’"):
        s = f"The workers{apostrophe} union called this 'good news' for residents."
        assert provider.prompt(s).endswith(json.dumps({"source":s},ensure_ascii=False)+"\n")
        assert not provider.proposals(s,b'[{"old":"good","new":"fine"}]').edits
    with pytest.raises(provider.InvalidInput):
        provider.prompt("The workers' union called it 'good news.")
