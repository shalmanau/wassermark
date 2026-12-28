"""CPU chat adapter for the pinned Fast-dLLM v2 diffusion checkpoint."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import torch

from . import qwen25 as fast


class _Matrix(torch.nn.Module):
    """Dynamic int8 activations with a separate symmetric scale per weight row."""

    def __init__(self, chunks):
        super().__init__()
        self.chunks = chunks

    def forward(self, x):
        outs = [torch.ops.quantized.linear_dynamic(x.float(), packed, False)
                for packed in self.chunks]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


class _Embedding(torch.nn.Embedding):
    def forward(self, token_ids):
        return super().forward(token_ids).float()


def _pack(weight, bias):
    fp = weight.float()
    scales = fp.abs().amax(dim=1).clamp_min_(1.e-10).div_(127)
    quant = torch.quantize_per_channel(fp, scales, torch.zeros_like(scales, dtype=torch.long),
                                       0, torch.qint8)
    return torch.ops.quantized.linear_prepack(quant, bias)


def _load(path):
    """Stream checkpoint tensors into packed matrices without making an FP32 model."""
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    path = Path(path)
    if path.name != "Fast_dLLM_v2_1.5B":
        raise ValueError("Expected Fast_dLLM_v2_1.5B")
    fast.verify(path)
    cfg = json.loads((path/"config.json").read_text())
    for name in ("model_type", "auto_map", "architectures", "torch_dtype", "dtype"):
        cfg.pop(name, None)
    config = Qwen2Config(**cfg)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
    model.model.rotary_emb = Qwen2RotaryEmbedding(config, device="cpu")
    source = str(path/"model.safetensors")
    # Keep one BF16 word embedding for lookup. Temporary FP32 chunks never
    # cover a full vocabulary. Each layer's own memory mapping is released
    # before the next, including during conversion of the large gated MLP.
    with safe_open(source, framework="pt", device="cpu") as file:
        weights = file.get_tensor("model.embed_tokens.weight")
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, torch.nn.Linear):
            continue
        chunks = []
        if name == "lm_head":
            for piece in weights.split(8192):
                chunks.append(_pack(piece, None))
        else:
            with safe_open(source, framework="pt", device="cpu") as file:
                bias = file.get_tensor(name+".bias").float() if layer.bias is not None else None
                chunks.append(_pack(file.get_tensor(name+".weight"), bias))
        owner, attr = name.rsplit(".", 1) if "." in name else ("", name)
        setattr(model.get_submodule(owner), attr, _Matrix(chunks))
    # Release the fully scanned mapping. Future token lookups touch only the
    # few embedding rows used in this conversation.
    del piece, weights
    with safe_open(source, framework="pt", device="cpu") as file:
        model.model.embed_tokens = _Embedding.from_pretrained(file.get_tensor("model.embed_tokens.weight"))
        for name, param in list(model.named_parameters()):
            if param.is_meta:
                owner, attr = name.rsplit(".", 1)
                setattr(model.get_submodule(owner), attr,
                        torch.nn.Parameter(file.get_tensor(name).float(), requires_grad=False))
    tok = Tokenizer.from_file(str(path/"tokenizer.json"))
    return fast.Qwen25(model, tok, "fast")


_TRANSLATION_SHA = {
    "ru-en": "535450eb5613f3cc912f9ca3e54cfef6c14d201b319c24a88faf776a65538b5d",
    "en-ru": "d15fa58c6bc3efd3629c1b6b86d9aa6d15d2751a4620aa4cdd7eed7b5cbe583b",
}


def _translator(path):
    from .encoders import Translator
    if fast.digest(path/"pytorch_model.bin") != _TRANSLATION_SHA[path.name]:
        raise ValueError(f"Unexpected OPUS-MT checkpoint for {path.name}")
    return Translator(path)


@torch.inference_mode()
def _translate(mt, texts, cancelled, limit, *, choice=None):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            _cancel(cancelled)
            return False

    _cancel(cancelled)
    batch = mt.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
    controls = {} if choice is None else dict(logits_processor=choice.translator(mt.tokenizer))
    out = mt.net.generate(**batch, **controls, do_sample=False, num_beams=1, max_new_tokens=limit,
                          stopping_criteria=StoppingCriteriaList([Stop()]))
    _cancel(cancelled)
    return mt.tokenizer.batch_decode(out, skip_special_tokens=True)


def _prompt(tok, messages, as_list, *, prose=False, length="original"):
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("The last message must be from the user")
    system = ("Give 12 distinct short items in English. Numbered list, one item per line. "
              "Use two or three words each, no explanations."
              if as_list else "Answer the question in simple English in one short sentence.")
    if prose:
        if as_list:
            raise ValueError("Choose either prose or a list")
        system = ("Answer in a single paragraph of four to six short, complete English sentences. "
                  "Be clear and give useful details. No heading or list.")
    if not as_list and length != 'original':
        amount = 'six to nine clear, substantive sentences'
        system = ('Answer the question accurately in simple English. Use '+amount+
                  ' in connected prose unless the user requested a different length or format. No filler.')
    start, end = "<|im_start|>", "<|im_end|>\n"
    enc = lambda text: tok.encode(text, add_special_tokens=False).ids
    text = enc(f"{start}system\n{system}{end}")
    turns = messages[-3:]
    if turns[0].get("role") == "assistant":
        turns = turns[1:]
    for i, message in enumerate(turns):
        role, value = message.get("role"), message.get("content")
        if role not in ("assistant", "user") or not isinstance(value, str) or not value.strip():
            raise ValueError("Expected text and a chat role")
        safe = value.strip().replace("<|", "‹|").replace("|>", "|›")
        body = enc(safe)
        if any(t >= fast.PAD for t in body):
            raise ValueError("Unsupported control token in message")
        limit = 224 if i == len(turns)-1 else 96
        text += enc(f"{start}{role}\n") + body[-limit:] + enc(end)
    prefix = "1. " if as_list else ""
    return text + enc(f"{start}assistant\n{prefix}"), prefix


def _cancel(cancelled):
    if cancelled():
        raise RuntimeError("Generation cancelled")


def _conditional_logits(values, candidates, temperature, shift):
    """Bias content after selecting slots. Keep every stopping probability."""
    base = values / temperature
    if shift is None:
        return base
    ordinary = candidates < fast.PAD
    adjustment = shift[candidates.clamp_max(fast.PAD-1)] / temperature
    content = base.masked_fill(~ordinary, -torch.inf)
    normalizer = (torch.logsumexp(content+adjustment, -1, keepdim=True)
                  - torch.logsumexp(content, -1, keepdim=True))
    return torch.where(ordinary, base+adjustment-normalizer, base)


def _choose(logits, open_slots, rng, threshold, temperature, shift=None):
    scores = logits[..., :fast.END+1].float()
    scores[..., fast.START] = -torch.inf
    confidence, top = scores.softmax(-1).max(dim=-1)
    confidence.masked_fill_(~open_slots, -torch.inf)
    commit = confidence > threshold
    commit.scatter_(1, confidence.argmax(-1, keepdim=True), True)
    commit &= open_slots
    if temperature:
        values, candidates = scores[commit].topk(16)
        adjusted = _conditional_logits(values, candidates, temperature, shift)
        sample = torch.multinomial(adjusted.softmax(-1), 1, generator=rng)
        top[commit] = candidates.gather(1, sample).squeeze(-1)
    return top, commit


class LiveDiffusion:
    """One local CPU model, one in-flight request. No prompt or output logs."""

    def __init__(self, path):
        self.net = _load(path)
        models = Path(path).resolve().parents[1]/"models"
        self.to_en = _translator(models/"ru-en")
        self.to_ru = _translator(models/"en-ru")

    def generate(self, messages, *, as_list: bool, seed: int, progress, cancelled,
                 mark=None, strength=.85, temperature=None, prose=False, length='original',
                 race=None, number=None) -> str:
        """Use temperature=.5 on both marked and matched unmarked comparisons."""
        return self._generate(messages, as_list=as_list, seed=seed, progress=progress,
                              cancelled=cancelled, mark=mark, strength=strength,
                              temperature=temperature, prose=prose, english=False, length=length,
                              race=race, number=number)

    def generate_english(self, messages, *, as_list=False, seed: int, progress, cancelled,
                         mark=None, strength=.85, temperature=None, prose=True) -> str:
        """Return the English draft, before any optional output translation."""
        return self._generate(messages, as_list=as_list, seed=seed, progress=progress,
                              cancelled=cancelled, mark=mark, strength=strength,
                              temperature=temperature, prose=prose, english=True)

    def _generate(self, messages, *, as_list, seed, progress, cancelled, mark, strength,
                  temperature, prose, english, length='original', race=None, number=None):
        _cancel(cancelled)
        if temperature is None:
            temperature = .5 if mark is not None else (.2 if as_list else .1)
        if not math.isfinite(temperature) or temperature < 0 or (mark is not None and not temperature):
            raise ValueError("A marked sample needs a positive finite temperature")
        requested = {}
        if mark is not None:
            if as_list:
                raise ValueError("Prose marking requires as_list=False")
            delta = torch.from_numpy(mark.shift_numpy(temperature, strength))
            if delta.shape != (fast.PAD,) or not torch.isfinite(delta).all():
                raise ValueError("Expected one finite weight per ordinary Qwen BPE")
            requested["shift"] = delta if strength else None
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("The last message must be from the user")
        messages = messages[-3:]
        if not all(m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
                   and m["content"].strip() for m in messages):
            raise ValueError("Expected text and a chat role")
        progress(0., "")
        ru = [i for i, m in enumerate(messages) if re.search("[а-яё]", m["content"], re.I)]
        if ru:
            translated = _translate(self.to_en, [messages[i]["content"] for i in ru], cancelled, 160)
            for i, text in zip(ru, translated, strict=True):
                messages[i] = dict(role=messages[i]["role"], content=text)
        prompt, prefix = _prompt(self.net.tokenizer, messages, as_list, prose=prose, length=length)
        choice = None
        if race is not None:
            from .projected_fast import PrefixChoice
            choice = PrefixChoice(race,number,seed)
            if len(messages)-1 not in ru or english:
                requested['choice'] = choice
        limit = (160 if as_list or prose else 56) if length=='original' or as_list else 208
        progress(.08, "")
        out = self._sample(prompt, prefix, limit, int(seed),
                           lambda f, text: progress(.08+.8*f, text), cancelled,
                           temperature=temperature, threshold=.5 if as_list else .55, **requested)
        if not out:
            raise RuntimeError("The model ended before producing an answer")
        if not english and len(messages)-1 in ru:
            progress(.9, out)
            if as_list:
                # Translate lines independently to keep boundaries and numbering.
                units = [re.sub(r"^(?:(?:\d+[.)]|[-*])\s*)+", "", s.strip()).strip()
                         for s in out.splitlines()]
                lines = [s for s in units if s][:12]
                if not lines:
                    raise RuntimeError("The model produced an empty list")
                translated = _translate(self.to_ru, lines, cancelled, 64)
                out = "\n".join(f"{i}. {s}" for i, s in enumerate(translated, 1))
            else:
                max_out = (220 if prose else 120) if length=='original' else max(160,2*limit)
                opt = {} if choice is None else {'choice':choice}
                out = _translate(self.to_ru, [out], cancelled, max_out, **opt)[0]
        _cancel(cancelled)
        progress(1., out)
        return out

    @torch.inference_mode()
    def _sample(self, prompt, prefix, limit, seed, progress, cancelled, *,
                temperature=.2, threshold=.7, subblock=8, shift=None, choice=None):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        ids, past, pads, ends = fast.padding_plan([prompt], limit, self.net.device)
        offset = int(ends[0])
        coords = torch.arange(ids.size(1), device=ids.device)
        generated = ids[0, offset:offset+limit]
        cache = None
        shown = ""

        def update():
            nonlocal shown
            _cancel(cancelled)
            seq = generated.tolist()
            n = next((i for i, token in enumerate(seq) if token >= fast.PAD), len(seq))
            stop = n == limit or seq[n] in (fast.PAD, fast.END)
            if n:
                # A UTF-8 character may end on the next BPE. Never display
                # unresolved slots or characters that are still incomplete.
                visible = self.net.tokenizer.decode(seq[:n]).rstrip("\ufffd")
                shown = (prefix+visible).strip() if visible.strip() else ""
            committed = limit - seq.count(fast.MASK)
            progress(1. if stop else min(.99, committed/limit), shown)
            _cancel(cancelled)
            return stop

        def finalize(start, end):
            nonlocal cache
            _cancel(cancelled)
            scores, cache = self.net.block_logits(ids[:, start:end], pads,
                    coords[end-start-1:end-start], cache=cache, update=True)
            if ids[0, end] == fast.MASK:
                selected, _ = _choose(scores, torch.ones((1, 1), dtype=torch.bool),
                                       rng, threshold, temperature, shift)
                if choice is not None and 0 <= end-offset < limit:
                    choice.choose(scores[0], [end-offset], generated)
                else:
                    ids[0, end] = selected[0, 0]
            return update()

        if past and finalize(0, past):
            return shown
        for start in range(past, ids.size(1), fast.BLOCK):
            block = ids[:, start:start+fast.BLOCK]
            for j in range(0, fast.BLOCK, subblock):
                view = block[:, j:j+subblock]
                slots = (coords[j:j+subblock]-1).clamp_min(0)
                for _ in range(subblock):
                    if not (view == fast.MASK).any():
                        break
                    _cancel(cancelled)
                    scores, _ = self.net.block_logits(block, pads, slots, cache=cache)
                    chosen, take = _choose(scores, view == fast.MASK, rng, threshold, temperature, shift)
                    if choice is not None:
                        indices = torch.where(take[0])[0]
                        slots_pos = (indices+start+j-offset).tolist()
                        valid = [q for q,z in enumerate(slots_pos) if 0 <= z < limit]
                        if valid:
                            chosen[0,indices[valid]] = choice.choose(scores[0,indices[valid]],
                                [slots_pos[q] for q in valid], generated)
                    view.copy_(torch.where(take, chosen, view))
                    if update():
                        return shown
            if start+fast.BLOCK < ids.size(1) and finalize(start, start+fast.BLOCK):
                return shown
        raise RuntimeError("Incomplete diffusion result")
