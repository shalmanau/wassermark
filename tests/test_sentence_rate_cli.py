from io import StringIO
import json

import pytest

from research.sentence_bytes.cli import main
from research.rewriting.editorial import rewritten


@pytest.mark.parametrize("a,representation,bits", [
    (["--text","парк"],"russian",21),
    (["--hex","d0bfd0b0d180d0ba"],"raw",64),
])
def test_word_and_raw_on_same_text(capsys,monkeypatch,a,representation,bits):
    main(["encode","--rate","--report",*a])
    pair = capsys.readouterr()
    assert json.loads(pair.err)["index_bits"] == bits
    after = rewritten()[0] + pair.out.split(".",1)[1]
    # Simulate retyping the visible words with different case and spacing.
    monkeypatch.setattr("sys.stdin",StringIO(after.upper().replace("Ё","Е").replace(" ","  ")))
    main(["decode","--rate"])
    got = json.loads(capsys.readouterr().out)
    assert got["detected"] and got["utf8"] == "парк"
    assert got["data_bytes"] == 8 and got["hex"]=="d0bfd0b0d180d0ba"
    assert got["index_bits"]==bits and got["representation"]==representation
    if representation == "russian":
        assert "bits" not in got and "binary" not in got
        assert got["value"] is None and got["states"]==1222980
    else:
        assert got["value"]=="15041970738288447674"


def test_rejects_weaker_rate_level():
    with pytest.raises(SystemExit):
        main(["encode","--rate","--alpha",".01"])


def test_saved_ocr_strings_are_read_without_side_information(capsys):
    from pathlib import Path
    from hashlib import sha256
    root = Path(__file__).parents[1]
    packet = root/"research/sentence_bytes/printed"
    log = json.loads((packet/"print.json").read_text())
    pdf = (root/"output/pdf/s12r-paper.pdf").read_bytes()
    assert log["pdf_sha256"] == sha256(pdf).hexdigest()
    for j,page in enumerate(log["pages"],1):
        for dpi,case in page["ocr"].items():
            path = packet/f"ocr-{j}-{dpi}.txt"
            assert sha256(path.read_bytes()).hexdigest() == case["text_sha256"]
            main(["decode","--rate",str(path)])
            got = json.loads(capsys.readouterr().out)
            if j==1 and dpi=="150":
                assert not got["detected"]
            else:
                assert got["detected"] and got["utf8"]=="парк"
                assert got["index_bits"] == (21 if j==1 else 64)
