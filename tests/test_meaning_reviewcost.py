import json
from pathlib import Path

from research.meaning_reviewcost.measure import Article, Sample, fit, leave_one_out, predict
from wassermark.meaning_pressure import Discourse
from wassermark.meaning_reviewcost import ReviewCost, _COSTS, family, surcharge
from wassermark.meaning_select import Choice
from wassermark.meaning_text import Edit


def test_families_remove_target_words_and_enumeration_length():
    assert family("dense-verb-делать") == family("dense-verb-создавать") == "dense-verb"
    assert family("dense-noun-слово") == "dense-noun"
    assert surcharge("flex-group-PROPN3") == surcharge("flex-group-PROPN6")
    assert surcharge("flex-unseen") == surcharge("flex")
    assert surcharge("unseen-kind") == surcharge("")
    assert all(k.isascii() and family(k) == k for k in _COSTS)


def test_estimates_match_report_and_independent_scorer():
    path = Path(__file__).parents[1] / "research" / "meaning_reviewcost" / "results.json"
    assert json.loads(path.read_text())["costs"] == _COSTS
    kinds = [*_COSTS, "flex-group-NOUN5", "dense-verb-слово", "forms-unseen", "unseen"]
    rows = Article("check", tuple(Sample(k, 0, 0, 0) for k in kinds))
    assert [row[3] for row in predict(rows, _COSTS)] == [surcharge(k) for k in kinds]


def test_two_levels_of_shrinkage_and_leave_one_article_out():
    def doc(label):
        return Article("A", (Sample("a-x", label, 1, 2), Sample("a-x", label, 2, 3)))

    other = Article("B", (Sample("a-y", 0, 2, 1), Sample("b", 1, 1, 2)))
    costs = fit([doc(2), other])
    overall = 10 * (4 + 4 + 0 + 1) / 4
    parent = (80 + 24 * overall) / 27
    assert costs[""] == overall
    assert costs["a"] == round(parent, 4)
    assert costs["a-x"] == round((80 + 8 * parent) / 10, 4)
    assert costs["b"] == round((10 + 24 * overall) / 25, 4)
    # Changing every label in the test article must leave its scores untouched.
    before, after = (leave_one_out([doc(label), other])[0] for label in (0, 2))
    assert [row[1:] for row in before] == [row[1:] for row in after]
    assert before[0][3] == before[1][3] == fit([other])["a"]


def test_extra_choice_and_original_order_are_preserved():
    text = "Три года прошло. Дом построен в 2013 году."
    start = text.index("2013")
    edits = [
        Edit(0, 3, "3", 0.9, "forms-count"),
        Edit(start, start + len("2013 году"), "2013-м", 1.1, "forms-year-case"),
    ]
    choices = [Choice(0, 1, 1, 0.9), Choice(6, 8, 1, 1.1)]
    old = list(Discourse(text).search(choices, edits, 1, 1))
    model = ReviewCost(text)
    plans = list(model.search(choices, edits, 1, 1))
    assert old == [(edits[0],)]
    assert plans == old + [(edits[1],)]
    assert model.price(plans[1]) < model.price(plans[0])
    assert not list(model.search(choices, edits, 0, 1))
    assert not list(model.search(choices, edits, 1, 64))


def test_keep_discourse_retries_and_avoid_duplicate_plans():
    text = "слово " * 65
    edits = [Edit(6 * i, 6 * i + 5, "фраза", 1, "substitute") for i in range(65)]
    choices = [Choice(i, i + 1, 1 << (i % 35), 1.0) for i in range(65)]
    target = (1 << 35) - 1
    old = Discourse(text)
    new = ReviewCost(text)
    base = list(old.search(choices, edits, target, 35))
    plans = list(new.search(choices, edits, target, 35))
    assert base and plans[: len(base)] == base
    assert len(plans) == len(set(plans)) <= len(base) + 1
    for changed in plans:
        assert len(changed) == 35
        assert {e.start // 6 % 35 for e in changed} == set(range(35))
        assert new.price(changed) == round(old.price(changed) + 35 * surcharge("substitute"), 4)


def test_preserve_both_raw_and_discourse_weighted_choices():
    text = "В мае учёные приехали. Три года прошло."
    i = text.index("Три")
    edits = [
        Edit(0, len("В мае учёные"), "Учёные в мае", 1.0, "flex-time-subject-date"),
        Edit(i, i + 3, "3", 1.2, "forms-count"),
    ]
    choices = [Choice(0, 3, 1, 1.0), Choice(4, 5, 1, 1.2)]
    old = list(Discourse(text).search(choices, edits, 1, 1))
    assert old == [(edits[0],), (edits[1],)]
    assert list(ReviewCost(text).search(choices, edits, 1, 1)) == old
