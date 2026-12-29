import io
import json

import pytest

from research.relation_payload.cli import main


SEED = ["--seed","619211"]


@pytest.mark.parametrize("theme",["concert","picnic"])
@pytest.mark.parametrize("options,code",[
    (["--presence"],None),(["--number","0","--bytes","4"],bytes(4)),
    (["--hex","00ff0100"],bytes.fromhex("00ff0100")),(["--text","парк"],"парк".encode())])
def test_stream_and_binary(tmp_path,capsys,monkeypatch,theme,options,code):
    main(["write",*SEED,"--theme",theme,*options])
    exercise = capsys.readouterr().out
    assert "619211" not in exercise
    monkeypatch.setattr("sys.stdin",io.StringIO("\n".join(exercise.split())))
    path = tmp_path/"payload.bin"
    main(["read",*SEED,"--join-lines","--joint","--save-bytes",str(path)])
    out = json.loads(capsys.readouterr().out)
    assert out["detected"] and out["theme"]==theme and out["p"]<.001
    assert out["bits"]==len(code or b"")*8
    if code is None:
        assert out["number"] is out["data_hex"] is None and not path.exists()
    else:
        assert out["data_hex"]==code.hex() and path.read_bytes()==code
        assert out["number"]==int.from_bytes(code,"big")


def test_file_certificate(tmp_path,capsys):
    path = tmp_path/"exercise.txt"
    main(["write",*SEED,"--output",str(path),"--animals","8","--text","Quiz"])
    main(["read",*SEED,"--input",str(path),"--certificate"])
    out = json.loads(capsys.readouterr().out)
    assert out["data_utf8"]=="Quiz" and out["one_word"]["all"]


def test_reject(tmp_path,capsys,monkeypatch):
    monkeypatch.setattr("sys.stdin",io.StringIO("No usable clues."))
    path = tmp_path/"payload.bin"
    main(["read",*SEED,"--save-bytes",str(path)])
    out = json.loads(capsys.readouterr().out)
    assert not out["detected"] and out["bits"] is None and not path.exists()


@pytest.mark.parametrize("args",[
    ["--number","256","--bytes","1"],["--number","1"],["--bytes","8","--text","1"],
    ["--number","-2","--bytes","8"],["--text","парк","--animals","8"],["--hex",""]])
def test_reject_invalid_width(args):
    with pytest.raises(SystemExit) as exc:
        main(["write",*SEED,*args])
    assert exc.value.code==2
