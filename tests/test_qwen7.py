"""One-device emulation of the two T4 hand-offs. No downloads or large weights."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM
from research.qwen7 import split
from research.qwen7.pilot import ARMS, sample
from research.walsh_clock import r2s
from wassermark.clock_race import Classes
from wassermark.qwen25 import MASK, Qwen25
from wassermark.walsh_local import LocalClasses

DEVICES = [torch.device('cpu'), torch.device('cpu')]


class Alphabet:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self, ids, **kwargs):
        return ''.join(chr(t) if 32<=t<127 else chr(97+t%26) for t in ids)


def config():
    cfg = Qwen2Config(vocab_size=152064, hidden_size=8, intermediate_size=12,
                      num_hidden_layers=3, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=2048,
                      tie_word_embeddings=False)
    cfg._attn_implementation = 'sdpa'
    return cfg


@pytest.fixture(scope='module')
def pair():
    cfg = config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3311)
        source = Qwen2ForCausalLM(cfg).eval()
    with torch.device('meta'):
        target = Qwen2ForCausalLM(copy.deepcopy(cfg))
    bridge = split.install(target, source.state_dict(), DEVICES, split=1)
    return source, target, bridge


@pytest.mark.parametrize('kind', ('ar','fast'))
def test_split_parity_with_cache(pair, kind):
    source, target, bridge = pair
    nets = [Qwen25(model, Alphabet(), kind) for model in (source, target)]
    prompt = [40+i%40 for i in range(64)]
    summary = split.cache_check(nets[1], prompt, DEVICES, split=1)
    assert summary == dict(n=3, length=32 if kind=='fast' else 33)
    outputs = []
    for net in nets:
        if kind == 'fast':
            pad = torch.zeros(1, dtype=torch.long)
            selected = torch.tensor([0, 7, 31])
            prefill, cache = net.block_logits(torch.tensor([prompt]), pad, selected, update=True)
            block = torch.full((1, 32), MASK, dtype=torch.long)
            partial, _ = net.block_logits(block, pad, selected, cache=cache)
            block[0, 0] = 45
            advanced, _ = net.block_logits(block, pad, selected, cache=cache)
            assert all(c.get_seq_length()==64 for c in cache.layers)
            out = [prefill, partial, advanced]
        else:
            with torch.inference_mode():
                prefill = net.model(input_ids=torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
                advanced = net.model(input_ids=torch.tensor([[77]]), use_cache=True,
                                     past_key_values=prefill.past_key_values, logits_to_keep=1)
                out = [prefill.logits, advanced.logits]
        outputs.append(out)
    for a,b in zip(*outputs, strict=True):
        assert torch.equal(a.argmax(-1), b.argmax(-1))
        assert torch.max(torch.abs(a-b)) <= 1.e-5
    assert bridge.copies is bridge.original is None


@pytest.mark.parametrize('kind', ('ar','fast'))
def test_all_arms_at_warmup_and_same_control(pair, kind):
    source, target, bridge = pair
    net = Qwen25(target, Alphabet(), kind)
    classes = {'clock':Classes(net.tokenizer), 'local':LocalClasses(net.tokenizer)}
    for arm in ARMS:
        before = bridge.calls
        output = sample(net, r2s.base.WARMUP, arm, 0, classes, limit=8, warm=True)
        assert bridge.calls-before == output['forwards']
        assert output['tokens'] <= 8 and output['model']==kind and output['seed']==40001
        assert json.loads(json.dumps(output, allow_nan=False))['source']=='warmup'
        if arm == 'plain':
            expected = r2s.base.generate(Qwen25(source, net.tokenizer, kind), r2s.base.WARMUP,
                                         'plain', 40001, None, 3211, limit=8, system=r2s.SYSTEM)
            assert output['ids'] == expected['ids']


def test_reject_bad_shards_and_nonfinite_data(tmp_path):
    p = tmp_path/'s.safetensors'
    expected = {'model.embed_tokens.weight':torch.ones(2, 3)}
    real = {k:v.bfloat16() for k,v in expected.items()}
    save_file(real, p)
    collected = {}
    split.load_shard(p, set(real), expected, collected, DEVICES)
    assert next(iter(collected.values())).dtype == torch.float16
    with pytest.raises(ValueError):
        split.load_shard(p, set(real), expected, collected, DEVICES)
    with pytest.raises(ValueError):
        split.load_shard(p, set(), expected, {}, DEVICES)
    for wrong in (torch.ones(2, 3), torch.ones(3, 2, dtype=torch.bfloat16)):
        save_file({'model.embed_tokens.weight':wrong}, p)
        with pytest.raises(ValueError):
            split.load_shard(p, set(real), expected, {}, DEVICES)
    save_file({'model.embed_tokens.weight':torch.full((2, 3), 1.e12, dtype=torch.bfloat16)}, p)
    with pytest.raises(FloatingPointError):
        split.load_shard(p, set(real), expected, {}, DEVICES)


def test_device_rules():
    assert split.device_number('model.layers.11.self_attn.k_proj.weight') == 0
    assert split.device_number('model.layers.12.self_attn.v_proj.bias') == 1
    assert split.device_number('lm_head.weight') == split.device_number('model.norm.weight') == 0
    with pytest.raises(ValueError):
        split.device_number('nonstandard.weight')
