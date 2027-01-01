"""Portable projection, actual local edits and additive decomposition."""

from itertools import combinations
from random import Random

import pytest

from wassermark.meaning_boundary import columns
from wassermark.meaning_invariant import Invariant, links
from wassermark.meaning_select import select
from wassermark.meaning_text import Edit, _pieces, apply, words


def value(text):
    return Invariant(_pieces(text)).value()


def test_neutral_run_preserves_signal_even_after_indels():
    doc = "Сначала лежали лопата бумага луна осина сад розы. Затем их убрали."
    original = value(doc)
    for replacement in ("", "бумага", "осина луна", "осина бумага луна"):
        assert value(doc.replace("бумага луна", replacement)) == original
    assert value(doc.replace("Сначала", "Затем", 1)) != original


def test_edge_sum_equals_traversal_and_group_symbols():
    rng = Random(194)
    alphabet = [
        "",
        "и",
        "да",
        "в",
        "сначала",
        "вновь",
        "был",
        "текст",
        "год",
        "2024",
        "why",
        "земляника",
    ]
    profile = Invariant(_pieces("Сначала было 12 слов. Вновь появился текст!"))
    for _ in range(120):
        left, right = rng.choices(alphabet, k=2)
        sequence = rng.choices(alphabet[1:], k=rng.randrange(16))
        actual = links(profile.key, left, sequence, right)
        expected = 0
        for a, b in zip((left, *sequence), (*sequence, right)):
            expected ^= links(profile.key, a, (), b)
        assert actual == expected
    assert list(profile.symbols(5)) == [
        links(profile.key, "", words(group), "") & 31
        for group in ("Сначала было 12 слов", "Вновь появился текст")
    ]
    assert not list(Invariant(_pieces("")).symbols(5))
    with pytest.raises(ValueError):
        list(profile.symbols(0))


def test_local_deltas_compose_at_disjoint_intervals():
    text = "Сначала было три лодки. Потом появился новый паром. Прошло 10 лет."
    replacements = [
        ("Сначала", "Сперва"),
        ("было", "стало"),
        ("три", "3"),
        ("лодки", "парусника"),
        ("Потом", "Затем"),
        ("новый", "первый"),
        ("10", "десять"),
    ]
    edits = [Edit(text.index(a), text.index(a) + len(a), b) for a, b in replacements]
    profile = Invariant(_pieces(text))
    opts, variants = columns(profile, edits, 64)
    assert len(opts) >= 4
    for size in (1, 2, 3):
        for chosen in combinations(range(len(opts)), size):
            if any(opts[i].end > opts[j].start for i, j in zip(chosen, chosen[1:])):
                continue
            after = apply(text, [variants[i] for i in chosen])
            goal = value(text)
            for i in chosen:
                goal ^= opts[i].delta
            assert (goal ^ value(after)) & ((1 << 64) - 1) == 0


def test_reading_does_not_need_editing_records():
    import re

    pairs = {"Сначала": "Сперва", "К примеру": "Например", "Вновь": "Снова"}
    text = " ".join(
        f"{prefix} изучили образец под номером {k}." for k in range(44) for prefix in pairs
    )
    edits = [Edit(*m.span(), pairs[m[0]]) for m in re.finditer("|".join(pairs), text)]
    p = Invariant(_pieces(text))
    choices, bank = columns(p, edits, 44)
    expected = 0xB65023C1E2A
    selected = select(choices, (p.value() ^ expected) & ((1 << 44) - 1), 44)
    assert selected
    output = apply(text, [bank[i] for i in selected])
    assert (value(output) & ((1 << 44) - 1)) == expected
    assert (value(output.upper()) & ((1 << 44) - 1)) == expected


def test_one_frequent_change_fails_to_span_every_bit():
    # The odd group multiplier preserves trailing zeroes. A high count of
    # identical edits alone is not a guarantee of rank.
    import re

    text = " ".join(f"Сначала изучили образец под номером {k}." for k in range(85))
    edits = [Edit(*m.span(), "Сперва") for m in re.finditer("Сначала", text)]
    p = Invariant(_pieces(text))
    choices, _ = columns(p, edits, 44)
    assert len(choices) == len(edits)
    assert all(c.delta & 7 == 0 for c in choices)
    assert select(choices, 1, 44) is None
