import json

import pytest

from .fresh import MissingEdge, forward, run


def example(root):
    a, b = "Первый абзац 42.", "Следующий текст 445."
    # A synthetic identity graph. The selected ID makes the first form
    # carry 0x1900 and the second form carry 0x19 in the low byte.
    values = [
        dict(text=a, after=a, edit=None, cost=0),
        dict(
            text=b,
            after=b,
            cost=2,
            edit=dict(start=0, end=len(a), text=b, kind="group"),
            ops=[
                dict(start=0, end=6, text="Следующий"),
                dict(start=7, end=15, text="текст 445"),
            ],
        ),
    ]
    doc = dict(id="66991", index=0, text=a, rows=[dict(start=0, old=1, values=values)])
    (root / "0.json").write_text(json.dumps(doc))
    (root / "0.jsonl").write_text("".join(json.dumps([s, s]) + "\n" for s in (a, b)))
    return doc


def test_fresh_all_formats_grouped_edits_and_pending_inputs(tmp_path):
    doc = example(tmp_path)
    out = tmp_path / "verified.json"
    (result,) = run(tmp_path, out, 0, 2, ready_only=True)
    assert result["forms"] == 2
    (plain,) = result["widths"][8]["tests"]
    wide, checked = result["widths"][16]["tests"]
    assert [t["recovered"] for t in (plain, wide, checked)] == [25, 6400, 25]
    assert [t["reachable"] for t in (plain, wide, checked)] == [2, 2, 1]
    assert plain["edits"] == 1 and plain["operations"] == 2
    assert checked["operations"] == 0
    assert json.loads(out.read_bytes())[0]["id"] == doc["id"]
    old = out.read_bytes()
    with pytest.raises(FileNotFoundError):
        run(tmp_path, out, 1, 2)
    assert out.read_bytes() == old


def test_incomplete_or_conflicting_edges_are_not_refusals(tmp_path):
    example(tmp_path)
    pairs = tmp_path / "0.jsonl"
    pairs.write_text("")
    out = tmp_path / "report.json"
    with pytest.raises(MissingEdge):
        run(tmp_path, out, 0, 1)
    assert not out.exists()
    pairs.write_text('["A", "B"]\n["A", "C"]\n')
    with pytest.raises(ValueError, match="inconsistent"):
        forward(pairs)
    with pytest.raises(ValueError, match="must not replace"):
        run(tmp_path, pairs)
