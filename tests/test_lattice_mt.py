"""Model-free checks of lexical alternatives and conservative refusal."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from wassermark import lattice_mt as mt


def fixture(monkeypatch, fn):
    live = SimpleNamespace(to_ru="ru", to_en="en")
    x = mt.LatticeMT.from_loaded(live)
    monkeypatch.setattr(x, "_beam", fn)
    return x


def test_surface_guards_and_ordinary_words():
    assert mt.lexical_key(" Лёд,  вода!  123 ") == mt.lexical_key("ЛЕД вода")
    assert mt.numbers("−3,5 %") == mt.numbers("-3.5%")
    assert mt.negative("doesn’t travel") and mt.negative("Никуда не летает")
    assert not mt.negative("Иней появляется ночью")
    assert mt._surface_ok("The cost did not fall by 3.5%.", "Цена не упала на 3,5 %.", "ru")
    for out in ("Цена упала на 3,5 %.", "Цена не упала на 5,3 %.",
                "Цена не упала на 3,5.", "Цeна не упала на 3,5 %."):
        assert not mt._surface_ok("The cost did not fall by 3.5%.", out, "ru")
    with pytest.raises(ValueError):
        mt._plain("this\u200bis a test")


def test_lattice_can_return_less_than_k(monkeypatch):
    text = "The density of ice is lower than the density of water."
    options = [
        "Плотность льда ниже плотности воды.",
        "Плотность льда ниже плотности воды!",
        "Плотность льда не ниже плотности воды.",
        "Плотность льда меньше плотности воды.",
        "Плотность льда ниже плотности 2 литров воды.",
        "Плотность льда ниже плотности \u200bводы.",
        "Научное объяснение отсутствует.",
    ]
    engine = fixture(monkeypatch, lambda *args: options)
    assert engine.candidates(text) == [options[0], options[3]]


def test_lattice_rejects_lost_names(monkeypatch):
    text = "Maria did not travel to Berlin in 2024."
    def beam(engine, sentence, count, cancelled):
        if engine == "ru":
            return ["Мария не ездила в Берлин в 2024 году."]
        return ["Mary did not travel to Berlin in 2024."]
    engine = fixture(monkeypatch, beam)
    assert engine.candidates(text) == []


def test_initial_translated_name_is_checked(monkeypatch):
    text = "The oldest city in this example is Berlin."
    options = ["Берлин в этом примере самый старый город.",
               "Париж в этом примере самый старый город."]
    def beam(engine, sentence, count, cancelled):
        return options if engine == "ru" else [text]
    engine = fixture(monkeypatch, beam)
    assert engine.candidates(text) == options[:1]


def test_pivot_and_cancellation(monkeypatch):
    calls = []
    def beam(engine, sentence, count, cancelled):
        calls.append(engine)
        return ["На этой картинке не видно льда."] if engine == "ru" else []
    engine = fixture(monkeypatch, beam)
    text = "The picture shows ice."
    assert engine.candidates(text, target="en", k=1) == [text] and not calls
    assert engine.candidates(text, target="en") == [text] and calls == ["ru"]
    with pytest.raises(RuntimeError, match="cancelled"):
        engine.candidates(text, cancelled=lambda: True)
    with pytest.raises(ValueError):
        engine.candidates(text, k=25)
    assert calls == ["ru"]
