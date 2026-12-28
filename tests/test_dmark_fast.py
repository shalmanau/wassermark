"""No downloads. The full DMark integration test uses a local, pinned checkout."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
from research.dmark_fast import upstream
from research.dmark_fast.run import ARMS, VOCAB, Sampler, evaluate, generate, score
from research.dmark_fast.table import Packed
from research.paired_prose.run import WARMUP
from wassermark.qwen25 import MASK, END, Qwen25


def test_full_packing_on_non_aligned_batches():
    source = torch.rand((72, 72), generator=torch.Generator().manual_seed(7)) < .5
    cfg = SimpleNamespace(vocab_size=72, gen_green_list=lambda j: source[j])
    packed = Packed.build(cfg, device='cpu', batch=17)
    assert packed.bits.numel() == 72*9
    for i in range(72):
        assert torch.equal(packed.get_col(i), source[:, i])
        assert torch.equal(packed.get_row(i), source[i])
    assert torch.equal(packed.at(torch.arange(72), torch.arange(72)), source.diag())


def test_bad_unverified_origin(tmp_path):
    src = tmp_path/'dmark'
    src.mkdir()
    (src/'__init__.py').write_text('raise RuntimeError()')
    with pytest.raises(ValueError):
        upstream.load(tmp_path)


@pytest.fixture(scope='module')
def module():
    if not os.environ.get('DMARK_CHECKOUT'):
        pytest.skip('Set DMARK_CHECKOUT to a checkout of the pinned upstream DMark')
    return upstream.load(Path(os.environ['DMARK_CHECKOUT']))


class SimpleBits:
    """Small deterministic fixture. It never substitutes for the published CUDA generator."""
    device = 'cpu'
    def __init__(self):
        self.vocab = torch.arange(VOCAB)
    def at(self, x, y):
        return ((x*7+y*13) % 17) < 8
    def get_row(self, x):
        return self.at(x, self.vocab)
    def get_col(self, y):
        return self.at(self.vocab, y)


def objects(module):
    bits = SimpleBits()
    mark = module.Watermark(module.Config(vocab_size=VOCAB, ratio=.5, key=3011, delta=2.,
                                         strategy='bidirectional'), bits)
    cfg = SimpleNamespace(gen_green_list=lambda idx: bits.get_row(int(idx)))
    return mark, module.Detector(cfg), bits


def test_detection_with_repeats_and_legacy_stop(module):
    mark, detector, table = objects(module)
    r = score([23, 24, 23, 24, 126081, 56], False, detector, table)
    assert r['n'] == 3 and r['unique_n'] == 2 and r['stopped']
    empty = score([], True, detector, table)
    assert empty['p'] == empty['unique_p'] == 1.
    assert mark.watermark_config.key == 3011


@pytest.mark.parametrize('arm', ARMS[1:])
def test_unconfirmed_context_and_scale(module, arm):
    mark, _, _ = objects(module)
    sampler = Sampler(module, mark, arm, last_prompt=7)
    values = torch.full((VOCAB,), -45.)
    values[44:84] = 4.
    torch.manual_seed(5)
    sampler.forward_done('cpu')
    a = sampler.draw(values, 0, [])
    sampler.draw(values, 2, [a, MASK])
    sampler.forward_done('cpu')
    b = sampler.draw(values, 1, [a])
    assert b < END and sampler.right == sampler.both == 1
    assert sampler.no_context == 1 and sampler.left == 2


class Alphabet:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])
    def decode(self, ids, **kwargs):
        return ''.join(chr(97+i%26) for i in ids)


def test_pilot_record_boundaries_and_full_warmup(module):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=1024)
    config._attn_implementation = 'sdpa'
    net = Qwen25(Qwen2ForCausalLM(config), Alphabet(), 'fast')
    mark, detector, table = objects(module)
    for arm in ARMS:
        trial = generate(net, WARMUP, arm, module, mark, 40001, limit=8)
        warm = dict(trial, **evaluate(net, WARMUP | {'answer': 'heat'}, trial, detector, table))
        assert json.loads(json.dumps(warm, allow_nan=False))['source'] == 'warmup'
        assert len(warm['scores']) == 25


def test_repeated_pair_exact_tail():
    import itertools
    from research.dmark_fast.report import weighted_sf
    for weights in ([], [1], [1, 4], [4, 4, 2], [1, 1, 1, 3, 5]):
        totals = [sum(w*b for w, b in zip(weights, bits))
                  for bits in itertools.product((0, 1), repeat=len(weights))]
        for k in range(-1, sum(weights)+2):
            assert weighted_sf(weights, k) == sum(t >= k for t in totals)/len(totals)


def test_controlled_scores_are_rechecked(module):
    from research.dmark_fast.report import inspect_score
    _, detector, table = objects(module)
    for ids in ([], [0], [1, 0, 2], [1, 2, 1, 2], [1, 2, 126348, 3]):
        for refuse in (True, False):
            s = score(ids, refuse, detector, table)
            out = inspect_score(s, ids, refuse)
            assert out['p'] == s['p'] and out['unique_p'] == s['unique_p']
            if refuse:
                assert out['weighted_p'] == 1.
            with pytest.raises(ValueError):
                inspect_score(dict(s, n=s['n']+1), ids, refuse)


def test_question_level_bootstrap():
    from research.dmark_fast.report import difference
    import numpy as np
    pairs = np.arange(12, dtype=float)/12
    assert difference(pairs, pairs) == {'delta':0., 'percentile95':[0., 0.]}
    with pytest.raises(ValueError):
        difference([1., 1.], [1., 1.])
