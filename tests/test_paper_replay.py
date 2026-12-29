from research.paper.replay import check


def test_printed_examples_are_recoverable_without_attachments():
    records = list(check())
    assert len(records) == 8
    assert [r["hex"] for r in records[:3]] == [None, "00", "0000"]
    assert records[3]["text"] != records[4]["text"]
    assert records[3]["value"] == records[4]["value"] == "парк"
    assert all(r["value"] == 2026 for r in records[5:])
    assert all(char.isalpha() or char in " .,?!-" for r in records for char in r["text"])
