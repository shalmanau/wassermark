from __future__ import annotations

import pytest

pytest.importorskip("pymorphy3", reason="optional Russian topic morphology")

from wassermark.prose_topics import topics


def test_no_key_or_private_input_needed():
    paragraph = ("Вера Петрова приехала в Москву в 2022 году. В музее она изучала старинные карты, "
                 "фотографии и планы улиц. По фотографиям ученики восстановили маршрут экспедиции. "
                 "На карте остались отметки.")
    result = topics(paragraph)
    assert result[:2] == ["карта", "фотография"]
    assert {"экспедиция", "маршрут", "музей"} <= set(result)
    assert {"год", "москва", "вера", "петров", "она"}.isdisjoint(result)
    assert result == topics(paragraph)
    assert all(t.islower() and t.isalpha() for t in result)


def test_empty_mixed_or_protected_tokens():
    for text in ("", "      ", "https://пример.рф/книга", "«Рукопись реки»",
                 "ООО МГУ СПб 3D-модель фото-кадр М-30 2022", "Ты, я и она.",
                 "Вера Петрова, Любовь, Надежда, Мария и Анна. Пётр вернулся в Минск.",
                 "В 2023 году мы стали писать.", "МГУ, РФ, ЛНР, СССР, БГУ, ЕС и США."):
        assert not topics(text)
    with pytest.raises(TypeError):
        topics(None)


def test_yo_normalization_and_seen_forms():
    assert topics("Ёлка, елка, ёлки и елки.") == ["ёлка"]
    assert topics("Ель. Ели. Ель.") == ["ель"]
    words = topics("Садовники собрали урожай. В саду много яблок. Зимой мы ели яблоки.")
    assert words[0] == "яблоко"
    assert "саженец" not in words
    assert len(set(t.replace('ё','е') for t in words)) == len(words)
    assert len(words) <= 64
