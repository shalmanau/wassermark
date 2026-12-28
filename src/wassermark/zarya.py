"""Small, single-example adapter for the MIT ai-forever/Zarya checkpoints.

The pinned source and origin of each constant are described in research/zarya.
Only stock Transformers Qwen3 classes and checked safetensors are loaded.
The two MDM phases follow the reference generate_samples. Plain AR is a
separate diagnostic of next-token logits, not their speculative slot decoder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch

SOURCES = json.loads(Path(__file__).with_suffix('.json').read_text())
PAD, START, END, MASK = 151643, 151644, 151645, 151669
MODES = ('ar', 'mdm', 'sequential', 'diffusion')


def _digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def fetch(root, name='Zarya-0.6B'):
    """Download only pinned data files. Verify before renaming a partial file."""
    import requests

    source = SOURCES[name]
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    # Validate small data before downloading an entire checkpoint.
    order = sorted(source['files'], key=lambda n: (n.endswith('.safetensors'), n))
    for filename in order:
        if filename.endswith('.safetensors'):
            backbone_config(json.loads((folder/'config.json').read_text()))
        digest = source['files'][filename]
        target = folder / filename
        if target.is_file() and _digest(target) == digest:
            continue
        partial = target.with_name(filename + '.part')
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{filename}"
                with requests.get(url, stream=True, timeout=(20, 180)) as response:
                    response.raise_for_status()
                    sha = hashlib.sha256()
                    with partial.open('wb') as fp:
                        for chunk in response.iter_content(2**20):
                            sha.update(chunk)
                            fp.write(chunk)
                if sha.hexdigest() != digest:
                    raise ValueError('checksum mismatch')
                partial.replace(target)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise RuntimeError(f'Download failed for {name}/{filename}') from None
                time.sleep(2**attempt)
    return folder


def backbone_config(data):
    """Use Qwen3's own default for layer_types if absent, as in Zarya-4B."""
    from transformers import Qwen3Config

    data = dict(data)
    if (data['model_type'] != 'zarya' or data['mask_token_id'] != MASK
            or data['alpha_0'] != .75 or data['noise_eps'] != .001
            or not data['tie_word_embeddings'] or data['time_conditioning']
            or data['use_sliding_window'] or data['sliding_window'] is not None
            or any(not data[f'{k}_shuffle'] or data[f'{k}_attn_mode'] != 'causal'
                   for k in ('diffusion', 'sequential'))):
        raise ValueError('Unsupported Zarya configuration')
    for field in ('model_type', 'auto_map', 'architectures', 'dtype', 'torch_dtype'):
        data.pop(field, None)
    cfg = Qwen3Config(**data)
    if cfg.layer_types != ['full_attention'] * cfg.num_hidden_layers:
        raise ValueError('Zarya requires unwindowed attention in every layer')
    cfg._attn_implementation = 'sdpa'
    return cfg


def chat_text(messages, no_thinking=True):
    """Text-only case of the pinned Zarya chat template, ending with a user."""
    if not messages or messages[-1]['role'] != 'user':
        raise ValueError('Expected a user message last')
    parts = []
    for i, message in enumerate(messages):
        role, content = message['role'], message['content']
        if role not in ('user', 'assistant', 'system') or (role == 'system' and i):
            raise ValueError('Unsupported chat role')
        if role == 'assistant' and '</think>' in content:
            content = content.split('</think>')[-1].lstrip('\n')
        if any(s in content for s in ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<|mdm_mask|>')):
            raise ValueError('Reserved control token in chat')
        parts.append(f'<|im_start|>{role}\n{content}<|im_end|>\n')
    parts.append('<|im_start|>assistant\n')
    if no_thinking:
        parts.append('<think>\n\n</think>\n\n')
    return ''.join(parts)


def schedule(mode, prompt_length, new_tokens, steps, seed, *, shuffle_prompt=True):
    """Return original RoPE positions in causal order and widths of successive calls.

    The reference sorts *all* clean positions by random offsets as well, even
    though its docstring says it keeps the original order of the prompt.
    A private CPU generator makes the schedule reproducible across devices.
    """
    if mode not in MODES or min(prompt_length, new_tokens, steps) < 1:
        raise ValueError('Invalid mode or sequence length')
    n = prompt_length + new_tokens
    if mode == 'ar':
        return list(range(n)), [1] * new_tokens
    rng = torch.Generator(device='cpu').manual_seed(seed)
    left = new_tokens
    widths = []
    dt = 1. / steps
    for t in torch.linspace(1., dt, steps):
        a = .75 * (1. - .999 * t)
        b = .75 * (1. - .999 * (t - dt))
        p = (b-a) / (1.-a)
        width = int(torch.binomial(torch.tensor(float(left)), p, generator=rng))
        if 0 < width < left:
            widths.append(width)
            left -= width
    if mode == 'diffusion':
        widths.append(left)
        left = 0
    if mode == 'sequential':
        left = new_tokens
        widths = []
    offsets = .9 * torch.rand(n, generator=rng)
    offsets[prompt_length:] += 1.
    order = offsets.argsort().tolist()
    if not shuffle_prompt:
        order[:prompt_length] = range(prompt_length)
    if left:
        order[-left:] = sorted(order[-left:])
    return order, widths + [1]*left


def _confirmed(logits, threshold):
    """Confirm the first unknown and other high-confidence slots *before* sampling."""
    scores = logits[:, :END+1].float().clone()
    scores[:, START] = -torch.inf
    high = scores.softmax(-1).amax(-1) >= threshold
    high[0] = True
    return high.nonzero(as_tuple=True)[0].tolist()


def _draw(row, temperature, top_k, rng):
    scores = row[:END+1].float().clone()
    scores[START] = -torch.inf
    if not temperature:
        return int(scores.argmax())
    scores, ids = scores.topk(top_k)
    # This pilot restricts support and uses Gumbel-max on the shortlist.
    u = torch.rand(top_k, generator=rng, device=row.device)
    return int(ids[(scores/temperature - torch.log(-torch.log(u))).argmax()])


class Zarya:
    # Strategies may change which masked logits are read, never the positions
    # or scores that the network produced in the current forward pass.
    confirm_block = staticmethod(_confirmed)

    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = model.device

    @classmethod
    def load(cls, path, device='cpu', dtype=None):
        """One Qwen3 backbone for all modes. Refuse unverified assets."""
        from safetensors import safe_open
        from tokenizers import Tokenizer
        from transformers import Qwen3ForCausalLM
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        folder = Path(path)
        source = SOURCES.get(folder.name)
        if source is None or any(_digest(folder/k) != v for k, v in source['files'].items()):
            raise ValueError('Unexpected Zarya checkpoint or tokenizer')
        data = json.loads((folder/'config.json').read_text())
        config = backbone_config(data)
        with torch.device('meta'):
            model = Qwen3ForCausalLM(config)
        if dtype is None:
            dtype = torch.float32 if torch.device(device).type == 'cpu' else torch.float16
        expected = set(model.state_dict()) - {'lm_head.weight'}
        with safe_open(str(folder/'model.safetensors'), framework='pt', device='cpu') as fp:
            if {'backbone.'+k for k in expected} != set(fp.keys()):
                raise ValueError('Inconsistent backbone keys')
            state = {k: fp.get_tensor('backbone.'+k).to(device=device, dtype=dtype) for k in expected}
        state['lm_head.weight'] = state['model.embed_tokens.weight']
        model.load_state_dict(state, strict=True, assign=True)
        model.tie_weights()
        model.model.rotary_emb = Qwen3RotaryEmbedding(config, device=device)
        if any(x.is_meta for x in (*model.parameters(), *model.buffers())):
            raise RuntimeError('Uninitialized backbone state')
        return cls(model, Tokenizer.from_file(str(folder/'tokenizer.json')))

    @torch.inference_mode()
    def generate(self, messages, *, mode='mdm', max_new_tokens=64, steps=16,
                 seed=63001, temperature=.7, top_k=64, pick=None, use_cache=True,
                 shuffle_prompt=True, no_thinking=True, progress=None, cancelled=None,
                 block_size=8, threshold=.90):
        """Return visible text and the complete trajectory of model calls.

        pick(scores, position, prefix) receives unmodified 1-D logits and the
        original output position. Prefix contains MASK at still unknown slots.
        With a callback, temperature and top_k are the callback's responsibility.
        Stop as soon as the first EOS has no earlier unresolved positions.
        The extra 'block' mode always keeps the natural prompt order. It reads
        only masked slots, prioritizing those confident before sampling.
        """
        start = time.perf_counter()
        if temperature < 0 or not 1 <= top_k <= PAD:
            raise ValueError('Invalid sampling settings')
        prompt = self.tokenizer.encode(chat_text(messages, no_thinking), add_special_tokens=False).ids
        n = len(prompt)
        if MASK in prompt or n + max_new_tokens > 2048:
            raise ValueError('Masked prompt or context longer than validated 2048')
        if mode == 'block':
            if not 0 <= threshold <= 1 or min(block_size, max_new_tokens) < 1:
                raise ValueError('Invalid masked block settings')
            order = list(range(n + max_new_tokens))
            widths = [None]*max_new_tokens
        else:
            order, widths = schedule(mode, n, max_new_tokens, steps, seed, shuffle_prompt=shuffle_prompt)
        rng = torch.Generator(device=self.device).manual_seed(seed ^ 0x5D3A21)
        output = [MASK] * max_new_tokens
        events = []
        cache = None
        seen = n
        stop = max_new_tokens
        for step, k in enumerate(widths, 1):
            if cancelled is not None and cancelled():
                raise RuntimeError('Generation cancelled')
            if mode == 'block':
                k = min(block_size - (seen-n) % block_size, max_new_tokens - (seen-n))
            cached = cache.get_seq_length() if cache is not None else 0
            limit = seen if mode == 'ar' else seen + k
            positions = order[cached:limit]
            ids = [prompt[j] if j < n else output[j-n] for j in positions]
            result = self.model(
                input_ids=torch.tensor([ids], device=self.device),
                position_ids=torch.tensor([positions], device=self.device),
                attention_mask=torch.ones((1, limit), device=self.device, dtype=torch.long),
                past_key_values=cache, use_cache=use_cache, logits_to_keep=k)
            if use_cache:
                cache = result.past_key_values
                if mode != 'ar':
                    cache.crop(seen)
                if cache.get_seq_length() != seen:
                    raise RuntimeError('Cache contains masked slots')
            selected = range(k)
            if mode == 'block':
                selected = self.confirm_block(result.logits[0], threshold)
                if (not selected or min(selected) < 0 or max(selected) >= k
                        or selected != sorted(set(selected))):
                    raise ValueError('Block strategy must return increasing, valid positions')
                remaining = order[seen:seen+k]
                packed = selected + [j for j in range(k) if j not in selected]
                order[seen:seen+k] = [remaining[j] for j in packed]
            for j, slot in zip(selected, order[seen:seen+len(selected)], strict=True):
                index = slot - n
                row = result.logits[0, j]
                prefix = output[:index]
                token = (int(pick(row, index, prefix)) if pick is not None
                         else _draw(row, temperature, top_k, rng))
                if not (0 <= token < PAD or token in (PAD, END)):
                    raise ValueError('Sampler returned an invalid token')
                events.append(dict(step=step, position=index, token=token, ready=MASK not in prefix))
                output[index] = token
                if token in (PAD, END):
                    stop = min(stop, index)
            seen += len(selected)
            prefix_length = output.index(MASK) if MASK in output else max_new_tokens
            done = prefix_length >= stop
            if progress is not None:
                partial = self.tokenizer.decode(output[:min(stop, prefix_length)]).rstrip('\ufffd')
                progress(1. if done else (seen-n)/max_new_tokens, partial)
            if done:
                break
        ids = output[:stop]
        if MASK in ids:
            raise RuntimeError('Unresolved positions before EOS')
        return dict(text=self.tokenizer.decode(ids), ids=ids, calls=step, events=events,
                    seconds=time.perf_counter()-start, prompt_tokens=n, eos=stop < max_new_tokens)
