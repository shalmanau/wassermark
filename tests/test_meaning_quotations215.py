"""Preserve unquoted, attributed speech even after extraction strips markup."""

import pytest
from wassermark.meaning_native import preserve_speech
from wassermark.meaning_text import Edit


@pytest.mark.parametrize(
    "lead",
    [
        "Свой рассказ он начал так: ",
        "Повествователь вспоминает: …",
        "Перед ней был плакат:\n\n ",
        "Конец речи:\r\n\t",
        "Следующий абзац открылся репликой.\n— ",
    ],
)
def test_unmarked_direct_speech(lead):
    t = lead + "Кругом горел свет. Было хорошо.\nДругой абзац."
    start = t.index("Кругом")
    ops = [
        Edit(start - 1, start + 6, "Везде"),
        Edit(start, start + 6, "Везде"),
        Edit(t.index("хорошо"), t.index("хорошо") + 6, "неплохо"),
        Edit(t.index("Другой"), t.index("Другой") + 6, "Ещё один"),
    ]
    assert preserve_speech(t, ops) == (ops[-1],)


def test_normal_colon_and_time_remain_editable():
    text = "Было 12:15. В списке: кофе и чай."
    op = Edit(text.index("кофе"), text.index("кофе") + 4, "молоко")
    assert preserve_speech(text, [op]) == (op,)
