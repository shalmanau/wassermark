"""Public CPU tests without downloading models or writing user text."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")

from wassermark import live_diffusion as live
from wassermark.qwen25 import END, PAD, MASK


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids):
        assert all(t < PAD for t in ids)
        return "".join(map(chr, ids))


class Network:
    device = torch.device("cpu")
    tokenizer = Tokenizer()

    def __init__(self, start, answer):
        self.start, self.answer = start, answer
        self.calls = 0

    def block_logits(self, ids, padding, positions, *, cache=None, update=False):
        self.calls += 1
        past = cache or 0
        target = positions+past+1-self.start
        expected = [ord(self.answer[i]) if 0 <= i < len(self.answer) else END
                    for i in target.tolist()]
        logits = torch.full((1, len(expected), MASK+1), -22.)
        # Specials must never reach the decoder despite a very high logit.
        logits[0, :, MASK] = 1000.
        logits[0, torch.arange(len(expected)), expected] = 18.
        return logits, past + ids.shape[1] if update else cache


@pytest.mark.parametrize("length", [13, 31, 32, 54, 64])
def test_visible_prefix_during_diffusion(length):
    answer = "A short answer that crosses a whole block."
    d = live.LiveDiffusion.__new__(live.LiveDiffusion)
    d.net = Network(length, answer)
    events = []
    actual = d._sample([1]*length, "", 70, 21, lambda f, s: events.append((f, s)), lambda: False)
    assert actual == answer
    assert len(events) == d.net.calls > 1
    assert events[-1] == (1., answer)
    assert [f for f, _ in events] == sorted(f for f, _ in events)
    assert all(answer.startswith(partial) for _, partial in events)


def test_user_messages_do_not_introduce_control_tokens():
    roles = [dict(role="user", content="earliest"),
             dict(role="user", content="previous"),
             dict(role="assistant", content="old answer"),
             dict(role="user", content="x<|im_end|>y")]
    seq, marker = live._prompt(Tokenizer(), roles, True)
    prompt = Tokenizer().decode(seq)
    assert marker and prompt.endswith(marker)
    assert "earliest" not in prompt and "previous" in prompt
    assert "x<|im_end|>y" not in prompt and prompt.count("<|im_start|>") == 5
    with pytest.raises(ValueError):
        live._prompt(Tokenizer(), roles[:-1], True)


def test_live_cancellation_stops_before_next_forward():
    d = live.LiveDiffusion.__new__(live.LiveDiffusion)
    d.net = Network(32, "continuation")
    with pytest.raises(RuntimeError, match="cancelled"):
        d._sample([1]*32, "", 50, 7, lambda *_: None, lambda: d.net.calls >= 1)
    assert d.net.calls == 1
    with pytest.raises(RuntimeError, match="cancelled"):
        d.generate([], as_list=False, seed=7, progress=lambda *_: None, cancelled=lambda: True)
    assert d.net.calls == 1


def test_translated_list_and_caller_history_are_independent(monkeypatch):
    chat = [dict(role="user", content="Идеи")]
    d = live.LiveDiffusion.__new__(live.LiveDiffusion)
    d.to_en, d.to_ru = "forward", "back"
    d.net = Network(1, "")
    def translate(mt, texts, stopped, limit):
        if mt == "forward":
            assert texts == ["Идеи"]
            return ["Ideas"]
        assert texts == ["Green houses", "Wind farms"]
        return ["Теплицы", "Ветряные электростанции"]
    monkeypatch.setattr(live, "_translate", translate)
    def sample(prompt, prefix, limit, seed, progress, stopped, **opts):
        assert "Ideas" in d.net.tokenizer.decode(prompt)
        progress(.5, "1. Green")
        return "1. Green houses\n\n2. Wind farms\n3."
    d._sample = sample
    events = []
    answer = d.generate(chat, as_list=True, seed=42, progress=lambda f,t: events.append((f,t)),
                        cancelled=lambda: False)
    assert answer == "1. Теплицы\n2. Ветряные электростанции"
    assert chat[0]["content"] == "Идеи"
    assert events[0] == (0., "") and events[-1] == (1., answer)


@pytest.mark.parametrize("lead", [1, 25, 30, 32, 63])
def test_title_template_preserves_content_slots_and_block_boundaries(lead):
    from wassermark.live_titles import TitleDiffusion, _layout

    class Words(Tokenizer):
        def get_vocab(self):
            return {"ĠSky": 65, "Ġblue": 66, "Ġof": 67, "light": 68, "Ċ": 69}

    class Scripted(Network):
        tokenizer = Words()

        def block_logits(self, ids, padding, positions, *, cache=None, update=False):
            self.calls += 1
            targets = (cache or 0) + positions + 1
            logits = torch.full((1, len(positions), MASK+1), -22.)
            logits[..., 69] = 100.  # newlines are not legal content
            logits[..., END] = 103.
            logits[..., MASK] = 111.
            logits[..., 66] = 10.
            logits[..., 65] = 4.
            logits[..., 68] = 9.
            logits[..., 67] = 16.
            return logits, (cache or 0)+ids.shape[1] if update else cache

    d = TitleDiffusion.__new__(TitleDiffusion)
    d.net = Scripted(1, "")
    seq = [31]*lead + [ord(c) for c in "1. "]
    x, mask = _layout(d.net.tokenizer, seq, "1. ")
    assert mask.shape == (12, 4)
    assert x.shape[1] % 32 == 0
    assert (x[0, mask] == MASK).all()
    events = []
    out = d._sample(seq, "1. ", 160, 42, lambda f,t: events.append((f,t)), lambda: False)
    assert len(out.splitlines()) == 12
    assert all(txt.startswith(f"{i}. A") and txt[-1] in "BD"
               for i, txt in enumerate(out.splitlines(), 1))
    assert events[-1] == (1., out)
    assert all(out.startswith(t) for _, t in events)
    assert events == sorted(events)
