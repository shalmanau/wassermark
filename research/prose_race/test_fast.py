"""Model-free checks for Fast-dLLM commitment, lexical races and cache boundaries."""
from types import SimpleNamespace
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.prose_race.fast import Decision, FastRace, temperature
from wassermark import qwen25 as fast
from wassermark.live_diffusion import _prompt
from wassermark.projected_race import ProjectedRace


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])
    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)


class Model:
    device = torch.device('cpu')
    tokenizer = Tokenizer()

    def __init__(self, messages, text):
        self.offset = len(_prompt(self.tokenizer, messages, False, prose=True)[0])
        self.text = text
        self.calls = 0

    def block_logits(self, ids, pads, positions, *, cache, update=False):
        self.calls += 1
        length = cache or 0
        target = positions+length+1-self.offset
        token = [ord(self.text[i]) if 0 <= i < len(self.text) else fast.END
                 for i in target.tolist()]
        logits = torch.full((1, len(token), fast.MASK+1), -32.)
        logits[..., fast.MASK] = 100.
        logits[..., fast.START] = 101.
        logits[0, torch.arange(len(token)), token] = 40.
        return logits, (length+ids.size(1)) if update else cache


@pytest.mark.parametrize('mode', ['plain', 'marked', 'raw'])
def test_limit_and_repeated_words(mode, tmp_path):
    prompt = [dict(role='user', content='Why is the sky blue?')]
    answer = 'Light scatters in air and the sky looks blue.'
    model = Model(prompt, answer)
    reader = ProjectedRace(model.tokenizer, bytes(32))
    adapter = FastRace(model, reader)
    trace = tmp_path/'logits.npz'
    result = adapter.sample(prompt, mode=mode, seed=80, bit=1, trace_path=trace)
    assert result['text'] == answer and not result['at_limit']
    assert result['calls'] == model.calls
    assert result['n_tokens'] == len(answer)
    assert result['p'] == reader.detect(answer)['p']
    with np.load(trace, allow_pickle=False) as t:
        assert t['logits'].shape == (len(answer), 64)
        assert np.all(t['ready'])
        assert np.all(t['temperature'] == .5)
    result = adapter.sample(prompt, mode=mode, seed=80, bit=0, limit=17)
    assert result['text'] == answer[:17].strip() and result['at_limit']
    with pytest.raises(RuntimeError, match="cancelled"):
        adapter.sample(prompt, mode=mode, seed=80, bit=0, cancelled=lambda: True)


def test_temperature_and_grouped_mass():
    assert temperature(.1, False) == .5
    assert temperature(.99, True) == .5
    assert temperature(.001, True) == .9
    assert temperature(.725, True) == pytest.approx(.7)
    tok = Tokenizer()
    reader = ProjectedRace(tok, bytes(32))
    selector = Decision(reader, 'marked', 1, 2027)
    p = np.array([.25, .25, .5])
    values = np.log(p)*.9
    ids = np.array([ord('a'), ord('A'), ord('b')])
    selector.select(0, [], values, ids, .4)
    assert selector.races[0]['classes'] == 2
    assert selector.races[0]['winner_mass'] == pytest.approx(.5)
    selector.select(1, [fast.MASK], values, ids, .4)
    assert len(selector.races) == 1


def test_local_counter_for_fast_and_retyping():
    from wassermark.local_race import LocalRace
    from wassermark.projected_fast import PrefixChoice
    tok = Tokenizer()
    reader = LocalRace(tok, np.random.default_rng(42).bytes(32))
    selector = Decision(reader, 'marked', 1, 2027)
    values = np.log(np.array([.25, .25, .5]))*.9
    choices = np.array([ord('a'), ord('A'), ord('b')])
    selector.select(3, [ord('a')]*3, values, choices, .4)
    assert (ord('a'), 2) in selector.races
    assert selector.races[(ord('a'), 2)]['classes'] == 2
    selector.select(4, [fast.MASK]*4, values, choices, .4)
    assert len(selector.races) == 1
    ctrl = PrefixChoice(reader, 1, 2027)
    generated = torch.tensor([ord('a')]*3+[fast.MASK]*3)
    logits = torch.full((2, fast.MASK+1), -torch.inf)
    logits[:, choices] = torch.tensor(values, dtype=logits.dtype)
    ctrl.choose(logits, [3, 5], generated)
    assert ctrl.used == {(ord('a'), 2)}
