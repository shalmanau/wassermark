from io import StringIO
import json

import pytest

from research.sentence_bytes.cli import main
from wassermark.sentence_payload import segments


@pytest.mark.parametrize("args,expected",[
    ([],None),
    (["--text","парк"],"парк".encode().hex()),
    (["--value","0","--bits","64"],"00"*8),
    (["--hex","00ff00"],"00ff00"),
    (["--sync","--value","0","--bits","32"],"00"*4),
])
def test_cli_read_from_string(capsys,monkeypatch,args,expected):
    main(["encode","--report",*args])
    encoded = capsys.readouterr()
    assert json.loads(encoded.err)["width"]
    assert len(segments(encoded.out)) == 21
    # A completely unrelated first sentence. No length or metadata on reading.
    edited = "Об этом часто спрашивают дети." + encoded.out.split(".",1)[1]
    monkeypatch.setattr("sys.stdin",StringIO(edited))
    main(["decode"]+(["--sync"] if "--sync" in args else []))
    row = json.loads(capsys.readouterr().out)
    assert row["detected"] and row["hex"] == expected
    assert row["bits"] == 4*len(expected or "")
    if "--text" in args:
        assert row["utf8"] == "парк"


def test_rejects_bad_payload_and_key(capsys,tmp_path):
    path = tmp_path/"test.key"
    main(["keygen",str(path)])
    first = path.read_bytes()
    assert len(first)==44 and not (path.stat().st_mode & 0o077)
    for args in (
        ["keygen",str(path)],
        ["encode","--hex",""],
        ["encode","--text","наука"],
        ["encode","--value","0","--bits","40"],
        ["encode","--key-file",str(path),"--text","a","--hex","ff"],
    ):
        with pytest.raises(SystemExit):
            main(args)
    assert path.read_bytes() == first
    assert not capsys.readouterr().out
