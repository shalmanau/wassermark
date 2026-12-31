from wassermark.meaning_pressure import Style
from wassermark.meaning_select import Choice
from wassermark.meaning_text import Edit


def test_reverse_and_inflected_replacement_are_same_effect():
    t = "Фильмы и фильмам. Кинофильм."
    a = Edit(0, 6, "Кинофильмы")
    b = Edit(9, 16, "кинофильмам")
    i = t.index("Кино")
    c = Edit(i, len(t) - 1, "Фильм")
    style = Style(t)
    assert style.effect(a) == style.effect(b) == style.effect(c)
    assert style.price([a, b, c]) > sum(style.price([v]) for v in (a, b, c))


def test_repricing_is_local_and_keeps_first_candidate():
    t = "слово " * 65
    style = Style(t)
    bank = [Edit(6 * i, 6 * i + 5, "фраза") for i in range(65)]
    choices = [Choice(i, i + 1, 1 << (i % 35), 1.0) for i in range(65)]
    target = (1 << 35) - 1
    original = list(style.search(choices, bank, target, 35, tries=0))
    multiple = list(style.search(choices, bank, target, 35))
    assert len(original) == 1 and multiple[0] == original[0]
    assert len(set(multiple)) == len(multiple)
    assert min(map(style.price, multiple)) <= style.price(original[0])
    for changed in multiple:
        assert len(changed) == 35
        assert {e.start // 6 % 35 for e in changed} == set(range(35))


def test_moved_opening_costs_more_if_it_repeats_a_subject():
    from wassermark.meaning_pressure import Discourse, _displacement

    assert _displacement(("один", "два", "один"), ("один", "один", "два")) == 2 / 3
    assert _displacement(("один", "два"), ("один", "три")) == 0.0
    earlier = "Сергей приехал в Минск. "
    other = "Утром закончился дождь. "
    part = "В мае Сергей"

    def change(s):
        return Discourse(s + part + " вернулся.").local(
            Edit(len(s), len(s) + len(part), "Сергей в мае", kind="flex-time-subject-date")
        )

    assert change(earlier) > change(other) > 0


def test_second_selection_keeps_the_earlier_solutions():
    from wassermark.meaning_pressure import Discourse

    source = "В мае учёные приехали. В июне гости уехали."
    i = source.index("В июне")
    edits = [
        Edit(0, 12, "Учёные в мае", kind="flex-time-subject-date"),
        Edit(i, i + 11, "Гости в июне", kind="flex-time-subject-date"),
    ]
    choices = [Choice(0, 2, 1, 1.0), Choice(4, 6, 1, 1.0)]
    old = set(Style(source).search(choices, edits, 1, 1))
    new = set(Discourse(source).search(choices, edits, 1, 1))
    assert old and old <= new
