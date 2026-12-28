"""One-prompt GFusion adapter using stock Transformers 4.57.6.

No remote Python, templating engine, AutoModel or model-specific dependency.
The source of the entropy schedule is attributed in PLAN.md.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import torch
from tokenizers import Tokenizer
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM, DynamicCache
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3RotaryEmbedding

SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text())
QUESTIONS = Path(__file__).parents[1] / 'prose_race' / 'prompts.json'
BLOCK = 32
MASK = 128170
EOS = 2


def checked_data(directory, name):
    data = (Path(directory) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCES['files'][name]:
        raise ValueError(f'Unexpected SHA-256 for {name}')
    return data


def prepare(directory, questions=None):
    """Load verified tokenizer data. Render a single simple role sequence literally."""
    tok = Tokenizer.from_str(checked_data(directory, 'tokenizer.json').decode())
    roles = ('<s>', '</s>', '<|role_sep|>\n', '<|message_sep|>\n\n', '<|gigatoken_171|>')
    checks = [tok.token_to_id(x) for x in roles]
    if checks != [1, EOS, 128000, 128001, MASK]:
        raise ValueError(f'Special vocabulary mismatch: {checks}')
    template = checked_data(directory, 'chat_template.jinja').decode()
    start, end = '{%- set DEVSYSTEM -%}', '{%- endset -%}'
    if template.count(start) != 1 or end not in template.split(start)[1]:
        raise ValueError('Missing preamble')
    preamble = template.split(start)[1].split(end)[0].strip()
    if not preamble or any(tag in preamble for tag in ('{{', '{%', '{#')):
        raise ValueError('Non-literal preamble')
    bos, _, sep, boundary, _ = roles
    header = bos + 'developer system' + sep + preamble + boundary + 'user' + sep
    prompts = []
    if questions is None:
        questions = json.loads(QUESTIONS.read_text())[:3]
    for question in questions:
        text = header + question + boundary + 'assistant' + sep
        ids = tok.encode(text, add_special_tokens=False).ids
        if ids[0] != 1 or ids[-1] != 128000 or MASK in ids or ids.count(128001) != 2:
            raise ValueError('Unexpected role sequence')
        prompts.append(ids)
    return tok, prompts


def device_number(name, split=13):
    if name == 'model.embed_tokens.weight':
        return 0
    if name in ('model.norm.weight', 'lm_head.weight'):
        return 1
    if name.startswith('model.layers.'):
        return int(int(name.split('.')[2]) >= split)
    raise ValueError(f'Unrecognized parameter: {name}')


def inspect_data(directory):
    """Only build shapes. This function never fetches weights."""
    data = json.loads(checked_data(directory, 'config.json'))
    for field in ('auto_map', 'model_type', 'architectures', 'torch_dtype', 'transformers_version'):
        data.pop(field, None)
    cfg = DeepseekV3Config(**data)
    cfg._attn_implementation = 'eager'
    with torch.device('meta'):
        net = DeepseekV3ForCausalLM(cfg)
    index = json.loads(checked_data(directory, 'model.safetensors.index.json'))
    tensors = net.state_dict()
    weights = index['weight_map']
    if (tensors.keys() != weights.keys() or set(weights.values()) != SOURCES['bytes'].keys()
            or cfg.num_hidden_layers != 26 or not cfg.rope_interleave):
        raise ValueError('Unexpected model structure')
    budgets = [0, 0]
    for name, tensor in tensors.items():
        budgets[device_number(name)] += tensor.numel() * 2
    if sum(budgets) != index['metadata']['total_size']:
        raise ValueError('Unexpected weight size')
    tok, prompts = prepare(directory)
    budget_tokens = math.ceil((max(map(len, prompts)) + 96) / BLOCK) * BLOCK
    kv_bytes = (2 * 13 * budget_tokens * cfg.num_attention_heads
                * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim + cfg.v_head_dim))
    stats = dict(tensors=len(weights), parameters=sum(p.numel() for p in net.parameters()),
                 buffers=sum(budgets)//2 - sum(p.numel() for p in net.parameters()),
                 weight_bytes=budgets, weight_download_bytes=sum(SOURCES['bytes'].values()),
                 kv_bytes_per_device=kv_bytes, budget_tokens=budget_tokens,
                 ordinary=tok.get_vocab_size(with_added_tokens=False), vocab=tok.get_vocab_size(),
                 prompt_lengths=list(map(len, prompts)), rope_interleave=cfg.rope_interleave,
                 prompt_sha256=hashlib.sha256(QUESTIONS.read_bytes()).hexdigest())
    return net, weights, tok, prompts, stats


def install(net, state):
    net.load_state_dict(state, strict=True, assign=True)
    # This is the one non-persistent buffer missing from a safetensors checkpoint.
    net.model.rotary_emb = DeepseekV3RotaryEmbedding(
        net.config, device=net.model.embed_tokens.weight.device)
    if any(v.is_meta for v in [*net.buffers(), *net.parameters()]):
        raise ValueError('Uninitialized tensors')
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def block_forward(net, ids, cache, *, keep=False):
    """Evaluate one block on the completed prefix, with full attention in the block."""
    if net.config._attn_implementation != 'eager':
        raise ValueError('Explicit eager attention is required')
    model = net.model
    hidden = model.embed_tokens(ids.to(model.embed_tokens.weight.device))
    past = cache.get_seq_length()
    positions = torch.arange(past, past + ids.shape[1], device=hidden.device)
    rope = model.rotary_emb(hidden, positions[None])
    for layer in model.layers:
        target = layer.input_layernorm.weight.device
        if hidden.device != target:
            hidden = hidden.to(target)
            positions = positions.to(target)
            rope = tuple(v.to(target) for v in rope)
        hidden = layer(hidden, attention_mask=None, position_ids=positions[None],
                       past_key_values=cache, use_cache=True, cache_position=positions,
                       position_embeddings=rope)
    if not keep:
        cache.crop(past)
    expected = past + ids.shape[1] if keep else past
    if any(cache.get_seq_length(i) != expected for i in range(len(model.layers))):
        raise ValueError('Inconsistent completed blocks in the cache')
    if keep:
        return None
    return net.lm_head(model.norm(hidden)).float()


def reveal(block, logits, *, gamma=.70, mask=MASK):
    """Return absolute offsets within the block and the greedy tokens for this step."""
    if gamma < 0 or block.ndim != 1 or logits.ndim != 2 or len(block) != len(logits):
        raise ValueError('Invalid entropy schedule')
    offsets = (block == mask).nonzero().flatten().to(logits.device)
    if not offsets.numel():
        return [], []
    raw = logits.index_select(0, offsets).float()
    if not torch.isfinite(raw).all():
        raise FloatingPointError('Nonfinite denoising logits')
    raw[:, mask] = torch.finfo(raw.dtype).min
    lp = torch.log_softmax(raw, dim=-1)
    entropy = -(lp.exp() * lp).sum(-1)
    order = entropy.argsort()
    cumulative = entropy[order[:-1]].double().cumsum(0)
    k = int((cumulative <= gamma).sum()) + 1
    chosen = order[:k]
    return offsets[chosen].tolist(), raw[chosen].argmax(-1).tolist()


@torch.inference_mode()
def decode(net, prompt, *, limit=96, block_size=BLOCK, gamma=.70, mask=MASK, eos=EOS, sampler=None):
    """Greedy GFusion. EOS and output cap are applied to the visible text."""
    if mask in prompt or limit < 1 or block_size < 1:
        raise ValueError('Invalid decoding request')
    started = time.perf_counter()
    cache = DynamicCache(config=net.config)
    prompt_length = len(prompt)
    n_blocks = math.ceil((prompt_length + limit) / block_size)
    # Keep only integer IDs on CPU. All candidate probabilities stay on the final GPU.
    x = torch.full((block_size * n_blocks,), mask, dtype=torch.long, device='cpu')
    x[:prompt_length] = torch.tensor(prompt, dtype=torch.long)
    records, calls, commits, prefill = [], 0, 0, 0
    stop = False
    for start in range(0, len(x), block_size):
        block = x[start:start + block_size]
        if start + block_size <= prompt_length:
            block_forward(net, block[None], cache, keep=True)
            prefill += 1
            continue
        while (block == mask).any():
            logits = block_forward(net, block[None], cache)[0]
            offsets, tokens = reveal(block, logits, gamma=gamma, mask=mask)
            first = int((block == mask).nonzero()[0].item())
            calls += 1
            decisions = list(zip(offsets, tokens, strict=True))
            if sampler is not None:
                # The schedule is frozen before sampling. Sort only this fixed
                # set so earlier confirmed IDs can inform the public address.
                decisions.sort()
            for offset, token in decisions:
                if sampler is not None:
                    prefix = x[prompt_length:start+offset].tolist()
                    token = sampler.draw(logits[offset], prefix)
                records.append(dict(step=calls, position=start + offset - prompt_length,
                                    token=token, ready=first == offset))
                block[offset] = token
            generated = x[prompt_length:start + block_size]
            boundary = (generated == eos).nonzero().flatten()
            if boundary.numel() and not (generated[:int(boundary[0])] == mask).any():
                stop = True
                break
        if stop:
            break
        block_forward(net, block[None], cache, keep=True)
        commits += 1
    ids = x[prompt_length:prompt_length + limit].tolist()
    stopped = eos in ids
    if stopped:
        ids = ids[:ids.index(eos)]
    if mask in ids:
        raise ValueError('Incomplete denoising')
    for device in {net.model.embed_tokens.weight.device, net.lm_head.weight.device}:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    return dict(ids=ids, events=records, eos=stopped, calls=calls, commits=commits,
                prefill=prefill, seconds=time.perf_counter() - started)
