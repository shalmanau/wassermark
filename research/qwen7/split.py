"""One 7B Qwen2 or Fast model across two GPUs with the standard Transformers layers.

No automatic dispatch or downloaded Python. The input, norm, head and all
returned logits live on the first device. KV tensors stay with their layer.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from wassermark.qwen25 import Qwen25, SOURCES, digest

MODELS = {'ar':'Qwen2.5-7B-Instruct', 'fast':'Fast_dLLM_v2_7B'}
SPLIT = 12
DTYPE = torch.float16


def device_number(name, split=SPLIT):
    if name in ('model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight'):
        return 0
    if name.startswith('model.layers.'):
        return int(int(name.split('.')[2]) >= split)
    raise ValueError(f'Undeclared tensor {name}')


def checked(path, name):
    item = path/name
    if digest(item) != SOURCES[path.name]['files'][name]:
        raise ValueError(f'Bad checksum {path.name}/{name}')
    return item


def skeleton(path):
    if path.name not in MODELS.values():
        raise ValueError('Not a declared 7B model')
    family = next(k for k, v in MODELS.items() if v == path.name)
    conf = json.loads(checked(path, 'config.json').read_text())
    if family == 'fast' and conf.get('bd_size') != 32:
        raise ValueError('Wrong Fast block layout')
    for key in ('architectures', 'auto_map', 'model_type', 'torch_dtype', 'dtype'):
        conf.pop(key, None)
    cfg = Qwen2Config(**conf)
    if (cfg.num_hidden_layers != 28 or cfg.tie_word_embeddings or cfg.vocab_size != 152064
            or set(cfg.layer_types) != {'full_attention'} or cfg.hidden_size != 3584
            or cfg.num_key_value_heads != 4 or cfg.num_attention_heads != 28):
        raise ValueError('Unexpected 7B shapes')
    cfg._attn_implementation = 'sdpa'
    with torch.device('meta'):
        net = Qwen2ForCausalLM(cfg)
    weights = net.state_dict()
    index = json.loads(checked(path, 'model.safetensors.index.json').read_text())
    mapping = index['weight_map']
    files = {f for f in SOURCES[path.name]['files'] if f.endswith('.safetensors')}
    if weights.keys() != mapping.keys() or set(mapping.values()) != files or len(weights) != 339:
        raise ValueError('Index does not describe the declared network')
    budget = [0, 0]
    for name, value in weights.items():
        budget[device_number(name)] += 2*value.numel()
    if sum(budget) != index['metadata']['total_size'] or budget != [7773383680, 7457849344]:
        raise ValueError('Wrong memory estimate')
    head = cfg.hidden_size//cfg.num_attention_heads
    kv = [4*n*cfg.num_key_value_heads*head for n in (SPLIT, cfg.num_hidden_layers-SPLIT)]
    tok = Tokenizer.from_file(str(checked(path, 'tokenizer.json')))
    stats = dict(family=family, name=path.name, revision=SOURCES[path.name]['revision'],
                 weights=budget, tensors=len(weights), parameters=sum(budget)//2, kv_bytes_per_token=kv,
                 shards=len(files), context=cfg.max_position_embeddings)
    return net, tok, mapping, stats


def load_shard(path, names, expected, state, devices, *, split=SPLIT):
    with safe_open(path, framework='pt', device='cpu') as src:
        if names != set(src.keys()) or not set(state).isdisjoint(names):
            raise ValueError('Wrong shard membership')
        for name in sorted(names):
            tensor = src.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or tensor.shape != expected[name].shape:
                raise ValueError(f'Unexpected shape or dtype for {name}')
            dest = devices[device_number(name, split)]
            actual = tensor.to(dest, dtype=DTYPE)
            lo, hi = torch.aminmax(actual)
            if not (torch.isfinite(lo) & torch.isfinite(hi)).item():
                raise FloatingPointError(f'Weight outside FP16 range: {name}')
            state[name] = actual


class Bridge:
    """Transfer four shared arguments once per forward, and never move the KV object."""
    fields = ('attention_mask', 'position_ids', 'cache_position', 'position_embeddings')

    def __init__(self, devices, first, last):
        self.home, self.remote = map(torch.device, devices)
        self.first, self.last = first, last
        self.original = self.copies = None
        self.calls = 0

    def send(self, value):
        if value is None:
            return None
        if isinstance(value, tuple):
            return tuple(self.send(v) for v in value)
        return value.to(self.remote)

    def transfer(self, module, args, kwargs):
        i = module.self_attn.layer_idx
        if i == self.first:
            self.calls += 1
            self.original = {k:kwargs[k] for k in self.fields}
            self.copies = {k:self.send(v) for k,v in self.original.items()}
        for key in self.fields:
            if kwargs[key] is not self.original[key]:
                raise RuntimeError(f'Inconsistent shared {key} at layer {i}')
            kwargs[key] = self.copies[key]
        if len(args) != 1:
            raise RuntimeError('Unexpected decoder signature')
        if i == self.last:
            self.original = self.copies = None
        return (args[0].to(self.remote),), kwargs

    def norm(self, module, args):
        if self.copies is not None or len(args) != 1:
            raise RuntimeError('Incomplete second group of layers')
        return (args[0].to(self.home),)


def install(net, state, devices, *, split=SPLIT):
    """Attach the transfer hooks after checked tensors have been materialized."""
    if len(devices) != 2 or not 1 <= split < len(net.model.layers):
        raise ValueError('Need two groups of layers')
    net.load_state_dict(state, strict=True, assign=True)
    net.model.rotary_emb = Qwen2RotaryEmbedding(net.config, device=devices[0])
    if any(t.is_meta for t in [*net.buffers(), *net.parameters()]):
        raise RuntimeError('Uninitialized model state')
    for name, t in net.named_parameters():
        if t.device != torch.device(devices[device_number(name, split)]):
            raise RuntimeError(f'Misplaced weight {name}')
    bridge = Bridge(devices, split, len(net.model.layers)-1)
    for layer in net.model.layers[split:]:
        layer.register_forward_pre_hook(bridge.transfer, with_kwargs=True)
    net.model.norm.register_forward_pre_hook(bridge.norm)
    net.eval().requires_grad_(False)
    return bridge


def statistics(devices):
    return [dict(name=torch.cuda.get_device_name(d), free=torch.cuda.mem_get_info(d)[0],
                 allocated=torch.cuda.memory_allocated(d), peak=torch.cuda.max_memory_allocated(d),
                 reserved=torch.cuda.max_memory_reserved(d)) for d in devices]


def load(temp, family, devices):
    from research.qwen.q2 import fetch
    if len(devices) != 2 or min(x['free'] for x in statistics(devices)) < 12*2**30:
        raise RuntimeError('Two GPUs with 12 GiB free required')
    temp.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(temp).free < 16*2**30:
        raise RuntimeError('Not enough temporary storage for one model')
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        folder = fetch(Path(directory), MODELS[family])
        fetched = time.perf_counter()-start
        net, tok, mapping, stats = skeleton(folder)
        shapes, state = net.state_dict(), {}
        for file in sorted(set(mapping.values())):
            members = {k for k, v in mapping.items() if v == file}
            load_shard(checked(folder, file), members, shapes, state, devices)
            print(family, file, 'checked', len(members), flush=True)
        bridge = install(net, state, devices)
        del state, shapes
    stats.update(fetch_s=fetched, load_s=time.perf_counter()-start-fetched, prepared=statistics(devices))
    return Qwen25(net, tok, family), bridge, stats


@torch.inference_mode()
def cache_check(net, initial, devices, *, split=SPLIT):
    """Both the cache and the host-side selected positions must be on the expected devices."""
    x = torch.tensor([initial], dtype=torch.long, device=devices[0])
    if len(initial) < 64 or len(initial) % 32:
        raise ValueError('Supply complete blocks for checking')
    if net.family == 'fast':
        pad = torch.zeros(1, dtype=torch.long, device=devices[0])
        last = torch.tensor([31], device=devices[0])
        _, cache = net.block_logits(x[:, :32], pad, last, update=True)
        masks = torch.full((1, 32), 151665, dtype=torch.long, device=devices[0])
        partial, _ = net.block_logits(masks, pad, last, cache=cache)
        if partial.device != torch.device(devices[0]) or not torch.isfinite(partial).all():
            raise ValueError('Bad Fast partial output')
        expected = 32
    else:
        output = net.model(input_ids=x[:, :32], use_cache=True, logits_to_keep=1)
        out = net.model(input_ids=x[:, 32:33], use_cache=True, past_key_values=output.past_key_values,
                        logits_to_keep=1)
        if out.logits.device != torch.device(devices[0]) or not torch.isfinite(out.logits).all():
            raise ValueError('Bad AR cached output')
        cache, expected = out.past_key_values, 33
    if len(cache.layers) != net.model.config.num_hidden_layers:
        raise RuntimeError('Incomplete KV cache')
    for i, layer in enumerate(cache.layers):
        target = torch.device(devices[int(i >= split)])
        if layer.keys.device != target or layer.values.device != target or layer.get_seq_length() != expected:
            raise RuntimeError('KV cache on the wrong device or wrong length')
    return dict(n=len(cache.layers), length=expected)
