"""Smoke-check the public reconstruction of Russian editorial classes."""
from wassermark.prose_catalog import EXTRA
from wassermark.prose_variants import apply, collect


def test_catalogue_distinct_words():
    import re
    for _, variants, _ in EXTRA:
        forms = variants.split("|")
        assert len(set(tuple(re.findall("[а-я]+", t.lower().replace("ё", "е"))) for t in forms)) == len(forms)


def test_claims_and_numbers():
    text = ("В последующие годы исследователи вместе с коллегами работали над статьёй. "
            "В ходе исследования они наблюдали за уровнем воды в разных регионах. "
            "В самом конце года в отчёт вошли 12 наблюдений. "
            "Договор в области образования заключили в 1982 году. "
            "В ходе переговоров стороны обсудили сотрудничество между двумя странами. "
            "При прочих равных условиях сигнал меняется по мере роста температуры.")
    slots = collect(text)
    assert len(slots) >= 9
    for idx, slot in enumerate(slots):
        for digit, phrase in enumerate(slot.variants):
            choices = [s.current for s in slots]
            choices[idx] = digit
            result = apply(text, choices)
            assert result == text[:slot.start]+phrase+text[slot.end:]
            assert "1982" in result and "12 наблюдений" in result


def test_qualified_or_protected_statements():
    for text in ("В следующие годы он не был директором.", "«В сфере образования»",
                 "По его мнению, в ходе переговоров ничего не изменилось.",
                 "Свет виден в области тени.", "Вблизи поверхности Луны заметили объект."):
        assert not collect(text), text

