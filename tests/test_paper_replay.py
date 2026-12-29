from research.paper.replay import check


def test_printed_examples_are_recoverable_without_attachments():
    records = list(check())
    assert len(records) == 8
    assert [r["hex"] for r in records[:3]] == [None, "00", "0000"]
    assert records[3]["text"] != records[4]["text"]
    assert records[3]["value"] == records[4]["value"] == "парк"
    assert all(r["value"] == 2026 for r in records[5:])
    assert all(char.isalpha() or char in " .,?!-" for r in records for char in r["text"])


def test_public_length_replay_distinguishes_zero_prefixes():
    from research.paper.widths import verify

    records = list(verify())
    assert len(records) == 18
    for language in ("ru", "en"):
        group = [r for r in records if r["language"] == language]
        assert [r["bits"] for r in group] == list(range(0, 65, 8))
        assert [r["hex"] for r in group] == [None] + ["00" * i + "07" for i in range(8)]
        assert all(r["p"] <= .001 and r["original"] != r["edited"] for r in group)
        assert all(ch.isalpha() or ch in " .,'?!-" for r in group for ch in r["edited"])
