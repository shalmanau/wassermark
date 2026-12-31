"""Verify multiple test schedules and numeric shape at sentence boundaries."""
import re
from collections import Counter

from research.meaning_precision.confirmation import messages
from wassermark.meaning_native import prepare
from wassermark.meaning_text import Edit, apply


def test_distinct_4_byte_schedules_not_interchanged():
    sources = [dict(messages(str(i))) for i in range(1000)]
    assert all(len(s["ru"].encode()) == 4 and len(s["ru"]) == 2 for s in sources)
    assert all(re.fullmatch(r"[a-z]{4}", s["latin"]) for s in sources)
    assert all(len(bytes.fromhex(s["raw0"])) == 4 for s in sources)
    assert len(set(s["raw0"] for s in sources)) == 1000
    assert len(Counter("".join(s["ru"] for s in sources))) == 33


def test_capital_after_spelling_a_cardinal():
    for intro, numeral in [("", "Пять"), ("Следующий день. ", "Пять"), ("В комнате ", "пять")]:
        t = intro + "5 человек."
        a = len(intro)
        bank = prepare(t, [Edit(a, a + 1, "пять", kind="forms-count")])
        assert len(bank) == 1
        assert apply(t, bank) == intro + numeral + " человек."


def test_missing_space_still_preserves_sentence_case():
    from wassermark.meaning_native import prepare
    from wassermark.meaning_text import Edit

    text = "Парк построили.В том же году открыли школу."
    start = text.index("В том")
    edits = prepare(text, [Edit(start, start + len("В том же"), "в этом же", kind="forms-indexical")])
    assert [e.text for e in edits] == ["В этом же"]
