from types import SimpleNamespace
import pytest

from wassermark.local_race import LocalRace
from wassermark.prose_cli import cli, main, material, payload, result_dict
from wassermark.prose_generate import ProseWriter, vocabulary
from wassermark.prose_payload import ProseResult
from wassermark.walsh_local import LocalClasses, WalshLocal, cell

KEY = bytes(range(32))


@pytest.mark.parametrize("bits,value", [(8, 0), (8, 255), (16, 0), (16, 65535), (16, 126)])
def test_writer_uses_local_event_tape(bits, value):
    w = ProseWriter(None, KEY, bits=bits, value=value)
    actual = [w.uniform((-1, 0), i) for i in [3, 10, 11, 400]]
    ref = WalshLocal(LocalClasses(None), KEY, bits=bits, message=value)
    assert actual == [ref.uniform(cell((-1, 0), i), 0) for i in [3, 10, 11, 400]]


@pytest.mark.parametrize("bits,value", [(0, 0), (8, -1), (8, 256), (16, 65536), (1, 1),
                                       (8, True), (16, None), (0., None)])
def test_invalid(bits, value):
    with pytest.raises(ValueError):
        ProseWriter(None, KEY, bits=bits, value=value)


def test_control_and_presence():
    with pytest.raises(ValueError):
        ProseWriter(None, KEY, bits=8, value=1, plain=True)
    with pytest.raises(ValueError):
        ProseWriter(None, KEY, plain=True).uniform((4, 0), 77)
    assert ProseWriter(None, KEY).uniform((4, 0), 77) == LocalRace(None, KEY).uniform((4, 0), 77)


def test_cli_read_needs_text_and_no_model(tmp_path, capsys, monkeypatch):
    from io import StringIO
    toy = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[ord(c) for c in text]))
    monkeypatch.setattr("wassermark.prose_cli.vocabulary", lambda _: toy)
    monkeypatch.setattr("sys.stdin", StringIO("Это слишком коротко"))
    main(["read","--demo-key","2","--tokenizer","mock"])
    import json
    answer = json.loads(capsys.readouterr().out)
    assert not answer["detected"] and answer["value"] is None and "hex" not in answer


def test_keygen_and_tokenizer(tmp_path):
    p = tmp_path / "test.wmkey"
    main(["keygen", str(p)])
    assert p.stat().st_mode & 0o077 == 0
    key = material(SimpleNamespace(key_file=p))
    assert len(key) == 32
    with pytest.raises(SystemExit):
        main(["keygen", str(p)])
    assert p.read_bytes() == key
    with pytest.raises(ValueError):
        vocabulary(p)
    p.chmod(0o644)
    with pytest.raises(PermissionError):
        material(SimpleNamespace(key_file=p))


def test_cli_bytes_and_utf8():
    def parse(*opts):
        return payload(cli().parse_args(["write","--demo-key","1","--models","a","q",*opts]))
    assert parse() == (0, None)
    assert parse("--plain") == (0, None)
    assert parse("--value","255") == (8, 255)
    assert parse("--value","256") == (16, 256)
    assert parse("--value","0","--bits","16") == (16, 0)
    assert parse("--message","я") == (16, 0xd18f)
    assert parse("--message","A!") == (16, 0x4121)
    for opts in [("--message","abc"), ("--message","\n"), ("--bits","8"),
                 ("--message","A","--bits","16"), ("--value","65536")]:
        with pytest.raises(ValueError):
            parse(*opts)
    result = result_dict(ProseResult(True, 16, 0x0041, 0., "payload"))
    assert result["hex"] == "0041" and "as_utf8" not in result
    assert result_dict(ProseResult(True, 16, 0xd18f, 0., "payload"))["as_utf8"] == "я"
    assert "as_utf8" not in result_dict(ProseResult(True, 8, 255, 0., "payload"))
