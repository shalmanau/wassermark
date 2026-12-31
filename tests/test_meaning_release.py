"""Final checks for interaction errors that isolated alternatives miss."""
from types import SimpleNamespace
import pytest
from wassermark import meaning_native as native
from wassermark.meaning_text import Edit


def edit(text, old, new, kind):
    a = text.index(old)
    return Edit(a, a+len(old), new, 1.0, kind)


@pytest.mark.parametrize("text,old,new,kind", [
    ("Нашли менее 350 монет.", "менее 350", "менее чем чем 350", "adjacent"),
    ("Волкова ответила.", "Волкова", "Ирина Волкова", "reference-personal-full"),
    ("Если равны стороны, тогда равны углы.", "тогда", "в то время", "substitute"),
    ("Заявки принимаются не позднее 17 часов.", "позднее", "после этого", "substitute"),
    ("Пришли сын и дочь и их друзья.", "сын и дочь", "дочь и сын", "flex-group-NOUN2"),
    ("Ночью в журнале «Сад»", "Ночью в журнале", "В журнале ночью", "inside"),
])
def test_final_guard_rejects(text, old, new, kind):
    e = edit(text, old, new, kind)
    assert not native.safe_bank(text, (e,))


def test_exactly_one_retry_and_unaffected_passes(monkeypatch):
    t = "Если есть вода, тогда есть и лёд. Далее начался снег."
    a = edit(t, "тогда", "в то время", "substitute")
    b = edit(t, "Далее", "Затем", "substitute")
    c = edit(t, "тогда есть", "в то время имеется", "inside")
    history = []

    def plan(text, msg, bank, *, protect):
        history.append(bank)
        return SimpleNamespace(edits=[bank[0]])

    monkeypatch.setattr(native, "write", plan)
    assert native.checked_write(t, "aa", (a, b, c)).edits == [b]
    assert history == [(a, b, c), (b,)]
    history.clear()
    assert native.checked_write(t, "aa", (b, a)).edits == [b]
    assert history == [(b, a)]
