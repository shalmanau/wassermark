"""Test segmentation and refusal. Set WM_OPUS_MODELS for a real offline replay."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark import live_translate as mt
from wassermark.live_mark import MarkError


class Pieces:
    eos_token_id = 0

    def __init__(self, language):
        self.language = language
        self.received = []

    def __call__(self, parts, *, truncation, verbose):
        assert truncation is False
        self.received = list(parts)
        return {"input_ids": [[i+1] * len(s) for i,s in enumerate(parts)]}

    def pad(self, batch, **options):
        assert options == {"padding":True,"return_tensors":"pt"}
        return batch

    def batch_decode(self, batch, *, skip_special_tokens):
        assert skip_special_tokens
        return [self.language + "[" + self.received[ids[1]-1] + "]" for ids in batch]


class Network:
    def __init__(self):
        self.calls = 0

    def generate(self, input_ids, **options):
        self.calls += 1
        assert options["do_sample"] is False
        assert options["num_beams"] == 1
        assert options["forced_eos_token_id"] is None
        options["stopping_criteria"][0]()
        return SimpleNamespace(tolist=lambda: [[-1,seq[0],0] for seq in input_ids])


@pytest.fixture
def model():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return SimpleNamespace(**{
        "to_"+lang:SimpleNamespace(tokenizer=Pieces(lang),net=Network()) for lang in ("ru","en")
    })


def test_invalid_requests_rejected_before_model_access():
    for data, target in ((None, "en"), ("", "ru"), ("  ", "ru"),
                         ("text", "fr"), ("x"*24_001, "en"), ("text", "en")):
        with pytest.raises(MarkError):
            mt.translate(None, data, target)


def test_line_structure_abbreviations_and_numeric_details(model):
    source = "  •   Два слова.  Потом ещё одно!  \r\n\r\n\t2. Вчера\n(3) 150\n"
    expected = "  •   en[Два слова.]  en[Потом ещё одно!]  \r\n\r\n\t2. en[Вчера]\n(3) 150\n"
    assert mt.translate(model, source, "en") == expected
    assert model.to_en.tokenizer.received == ["Два слова.", "Потом ещё одно!", "Вчера"]
    assert model.to_ru.net.calls == 0
    english = 'Dr. Lewis paid 2.50 dollars. “Really?” Yes.'
    assert mt.translate(model, english, "ru") == 'ru[Dr. Lewis paid 2.50 dollars.] ru[“Really?”] ru[Yes.]'
    assert model.to_ru.net.calls == 1


def test_batches_recover_order_and_keep_all_sentences(model):
    sentences = [f"The parcel {i} has arrived." for i in range(32,0,-1)]
    source = " ".join(sentences)
    assert len(source) > mt._SOURCE
    out = mt.translate(model, source, "ru")
    assert out == " ".join("ru[" + s + "]" for s in sentences)
    assert model.to_ru.net.calls == 4


@pytest.mark.parametrize("text", [
    "x"*257, ("x"*240 + "\n") * 13, "One. " * 129, "1234. 🔆",
])
def test_reject_oversized_or_empty_fragments_without_generating(model, text):
    with pytest.raises(MarkError):
        mt.translate(model, text, "en")
    assert model.to_en.net.calls == 0


@pytest.mark.parametrize("response", [
    [[-1,1,1]], [[-1]+[1]*384+[0]], [], [[-1,1,0],[-1,1,0]],
])
def test_hitting_generation_cap_or_wrong_batch_size_is_not_success(model, response):
    model.to_en.net.generate = lambda **kwargs: SimpleNamespace(tolist=lambda: response)
    with pytest.raises(MarkError):
        mt.translate(model, "Текст.", "en")


def test_generation_budget_is_checked_inside_decode(model, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(mt, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    def step(**kwargs):
        clock[0] += 46
        kwargs["stopping_criteria"][0]()
        pytest.fail("A timed-out decoder cannot return partial text")
    model.to_en.net.generate = step
    with pytest.raises(MarkError,match="Время перевода"):
        mt.translate(model, "Текст.", "en")


def test_no_partial_results_or_new_lines(model):
    model.to_ru.tokenizer.batch_decode = lambda *a, **k: ["first", " "]
    with pytest.raises(MarkError):
        mt.translate(model, "First. Second.", "ru")
    model.to_ru.tokenizer.batch_decode = lambda *a, **k: ["first\nsecond"]
    assert mt.translate(model, "First.", "ru") == "first second"


@pytest.mark.parametrize("language,target,items", [
    ("ru", "en", ["Тёплый чай","Космическая станция","Горная дорога","Северное сияние",
                  "Речной порт","Железнодорожный мост","Начальная школа","Теннисный мяч",
                  "Зелёный лес","Уличный музыкант","Мороженое","Небольшой остров"]),
    ("en", "ru", ["Warm tea","Space station","Mountain road","Northern lights",
                  "River port","Railway bridge","Primary school","Tennis ball",
                  "Green forest","Street musician","Ice cream","Small island"]),
])
def test_offline_opus_order_examples_and_list(language, target, items):
    """Two known demonstrations, not a held-out estimate of detection rates."""
    location = os.environ.get("WM_OPUS_MODELS")
    if not location:
        pytest.skip("Set WM_OPUS_MODELS to a directory containing ru-en, en-ru and minilm")
    import numpy as np
    from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
    from wassermark.live_diffusion import _translator
    from wassermark.live_mark import ListChannel, parse_lines
    from wassermark.minilm import MiniLM

    root = Path(location)
    model = SimpleNamespace(**{"to_" + target: _translator(root / (language + "-" + target))})
    reader = CompleteExerciseReader(None, ExerciseKey.demo(2039)).events
    for data in (None, bytes.fromhex("07ea"), "парк".encode()):
        source = reader.write(data, lang=language)
        converted = mt.translate(model, source, target)
        assert converted != source
        verdict = reader.detect(converted)
        assert verdict.detected and verdict.data == data

    book = np.random.default_rng(2027).standard_normal((17,6,384))
    channel = ListChannel(MiniLM(root / "minilm"), book, words_only=True)
    source, _ = channel.mark(items, number=7)
    converted = mt.translate(model, source, target)
    assert converted != source
    assert len(converted.splitlines()) == len(items) == 12
    assert all(line.startswith("• ") for line in converted.splitlines())
    assert channel.detect(parse_lines(converted))["number"] == 7
