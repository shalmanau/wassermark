"""Paired Qwen3 and A2D-MDLM inference with a shared lexical watermark hook.

No Python files from a checkpoint are imported. The open Qwen3 implementation
in transformers==4.57.6 supports a precomputed attention dictionary. For A2D
we pass the *noncausal* padding mask directly, matching the model authors'
forward. The weights and the sampling loop also differ between the two models.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

from .diffusion import Bias, Sample, _sample_topk

ORDINARY = 151643
END_TEXT, IM_START, IM_END, MASK = 151643, 151644, 151645, 151669
SYSTEM = "You are a helpful AI assistant."
SOURCES = {
    "ar": (
        "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    "mdlm": (
        "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1", "c8d24a3f4adaeef46881b450e1bf7d1005203bd7",
        "3485d18016ce6c302e8973809b47aa6369d6612ef9978d0690b4575d1193e932",
        "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0",
    ),
}


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def chat_text(prompt: str, system: str | None = SYSTEM) -> str:
    """Single-turn, no-tool case of apply_chat_template(enable_thinking=False)."""
    head = "" if system is None else f"<|im_start|>system\n{system}<|im_end|>\n"
    return (
        f"{head}<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def preserve_stop(logits: Tensor, shifts: Tensor, candidates: Tensor) -> Tensor:
    """Renormalize the ordinary-token subdistribution at fixed stop probability."""
    ordinary = candidates < ORDINARY
    a = logits.masked_fill(~ordinary, -torch.inf)
    log_ratio = torch.logsumexp(a + shifts, -1, keepdim=True) - torch.logsumexp(a, -1, keepdim=True)
    return torch.where(ordinary, shifts - log_ratio, 0.0)


def _padded(ids, device):
    if not ids or any(not len(row) for row in ids):
        raise ValueError("Provide at least one nonempty sequence")
    width = max(len(row) for row in ids)
    x = torch.tensor([[END_TEXT] * (width-len(row)) + list(row) for row in ids], device=device)
    lengths = torch.tensor([len(row) for row in ids], device=device)
    valid = torch.arange(width, device=device)[None] >= width - lengths[:, None]
    return x, valid


def _topk(logits, k, temperature, allow_stop):
    if allow_stop:
        logits = logits[..., :IM_END + 1]
        logits[..., IM_START] = -torch.inf
    else:
        logits = logits[..., :ORDINARY]
    values, choices = logits.topk(k, dim=-1)
    return values.float() / (temperature or 1.0), choices


def _draw(raw, choices, state, positions, bias, rng, greedy, observe):
    if greedy:
        if bias is not None or observe is not None:
            raise ValueError("KL and a calibrated logit shift require positive temperature")
        return Sample(choices[..., 0], torch.zeros_like(raw[..., 0]), -raw.log_softmax(-1)[..., 0])
    if observe is not None:
        observe(state, positions, choices, raw)
    if bias is not None:
        safe = choices.clamp_max(ORDINARY - 1)
        if isinstance(bias, Tensor):
            delta = bias[safe]
        else:
            # At the hook boundary all specials and unresolved positions are unknown.
            delta = bias(state.masked_fill(state >= ORDINARY, 151936), positions, safe)
        adjusted = preserve_stop(raw, delta, choices)
        bias = lambda *_: adjusted
    return _sample_topk(raw, choices, state, positions, bias, rng)


@dataclass
class Output(Sample):
    """Fixed-size storage. Read only ids[i, :lengths[i]] for the visible text."""

    lengths: Tensor
    steps: int
    # Number of token slots filled for *each* row, including tails after EOS.
    computed: int


class Qwen3:
    def __init__(self, model, tokenizer, family: str):
        if family not in SOURCES:
            raise ValueError("family must be ar or mdlm")
        self.family = family
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = model.device

    @classmethod
    def load(cls, path, device="cpu", dtype=None):
        """Load a pinned local directory containing config, tokenizer and safetensors."""
        from safetensors import safe_open
        from tokenizers import Tokenizer
        from transformers import Qwen3Config, Qwen3ForCausalLM

        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        family = {"qwen3": "ar", "a2d-qwen3": "mdlm"}.get(config.get("model_type"))
        if family is None:
            raise ValueError("Expected Qwen3 or its A2D-MDLM conversion")
        _, _, weights_sha, tok_sha = SOURCES[family]
        weights, tokenizer = path / "model.safetensors", path / "tokenizer.json"
        if _digest(weights) != weights_sha or _digest(tokenizer) != tok_sha:
            raise ValueError(f"{family}: checkpoint or tokenizer does not match the pinned revision")
        with safe_open(str(weights), framework="pt", device="cpu") as f:
            if config.get("tie_word_embeddings") and not torch.equal(
                f.get_tensor("lm_head.weight"), f.get_tensor("model.embed_tokens.weight")
            ):
                raise ValueError("Checkpoint specifies tied weights but contains different matrices")
        for field in ("model_type", "auto_map", "architectures", "dtype", "torch_dtype"):
            config.pop(field, None)
        config = Qwen3Config(**config)
        if set(config.layer_types) != {"full_attention"}:
            raise ValueError("This adapter expects only full-attention layers")
        if dtype is None:
            dtype = torch.float32 if torch.device(device).type == "cpu" else torch.float16
        model = Qwen3ForCausalLM.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True,
            dtype=dtype, attn_implementation="sdpa",
        ).to(device)
        return cls(model, Tokenizer.from_file(str(tokenizer)), family)

    @torch.inference_mode()
    def masked_logits(self, x, valid, positions):
        """Denoiser at the requested *same* positions, with no causal mask."""
        if self.family != "mdlm":
            raise ValueError("Bidirectional attention requires the A2D checkpoint")
        n = x.shape[1]
        pos_ids = (valid.long().cumsum(-1) - 1).clamp_min(0)
        pad = torch.zeros_like(valid, dtype=self.model.dtype)
        pad.masked_fill_(~valid, torch.finfo(self.model.dtype).min)
        padding_only = pad[:, None, None, :].expand(-1, 1, n, -1)
        h = self.model.model(
            input_ids=x, position_ids=pos_ids, attention_mask={"full_attention": padding_only},
            use_cache=False,
        ).last_hidden_state
        selected = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return self.model.lm_head(selected)

    @torch.inference_mode()
    def sample(
        self, prompt_ids, *, max_new_tokens=64, steps=None, block_size=None, temperature=0.8,
        top_k=64, seed=42, bias: Bias = None, observe: Callable | None = None, stop_at_eos=True,
        predict_neighbors=False, observe_predictions: Callable | None = None,
    ) -> Output:
        """Sample from lists of unequal-length prefixes, sharing the top-k hook.

        Greedy mode (temperature=0) is for unmarked engineering checks. With
        positive temperature, additions are in post-temperature logit units.
        EOS mass among the base candidates is preserved at each visited state.
        predict_neighbors supplies raw top-1 guesses for unresolved tokens
        inside the current block to a bidirectional pair control. Those guesses
        are not committed. observe_predictions receives the corresponding
        provisional state just before each ordinary observe callback.
        """
        if max_new_tokens < 1 or not 1 <= top_k <= ORDINARY:
            raise ValueError("Expected max_new_tokens >= 1 and 1 <= top_k <= 151643")
        if temperature < 0 or not math.isfinite(temperature):
            raise ValueError("Temperature must be finite and nonnegative")
        if isinstance(bias, Tensor) and (bias.ndim != 1 or bias.numel() < ORDINARY):
            raise ValueError("Use at least one logit shift per ordinary Qwen BPE")
        prompt, valid = _padded(prompt_ids, self.device)
        b, prefix = prompt.shape
        n = max_new_tokens
        if n + prefix > self.model.config.max_position_embeddings:
            raise ValueError("Requested text exceeds checkpoint context length")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        x = F.pad(prompt, (0, n), value=MASK)
        valid = F.pad(valid, (0, n), value=True)
        state = x[:, prefix:]
        kl = torch.zeros((b, n), device=self.device)
        nll = torch.zeros_like(kl)
        finished = torch.zeros(b, dtype=torch.bool, device=self.device)
        calls, computed = 0, 0

        def commit(values, choices, positions, preview=None):
            nonlocal calls, computed
            if observe_predictions is not None:
                observe_predictions(preview if preview is not None else state)
            context = preview if predict_neighbors and preview is not None else state
            step = _draw(values, choices, context, positions, bias, rng, temperature == 0, observe)
            state.scatter_(1, positions, step.ids)
            kl.scatter_(1, positions, step.kl)
            nll.scatter_(1, positions, step.base_nll)
            calls += 1
            computed += positions.shape[1]
            return step.ids

        if self.family == "ar":
            if steps is not None or block_size is not None:
                raise ValueError("steps and block_size apply only to diffusion")
            inputs, cache = prompt, None
            pos = (valid.long().cumsum(-1) - 1).clamp_min(0)
            for i in range(n):
                result = self.model(
                    input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1,
                    attention_mask=valid[:, :prefix+i], position_ids=pos[:, :prefix] if i == 0 else pos[:, prefix+i-1:prefix+i],
                )
                cache = result.past_key_values
                values, choices = _topk(result.logits, top_k, temperature, stop_at_eos)
                inputs = commit(values, choices, prompt.new_full((b, 1), i))
                if stop_at_eos:
                    finished |= inputs[:, 0] >= ORDINARY
                    if finished.all():
                        break
        else:
            width = n if block_size is None else block_size
            steps = n if steps is None else steps
            if not 0 < width <= n or n % width or not 1 <= steps <= n or steps % (n // width):
                raise ValueError("Use equal-size blocks and a positive, equal number of steps per block")
            per_block = steps // (n // width)
            for offset in range(0, n, width):
                order = torch.arange(offset, offset+width, device=self.device).expand(b, -1)
                for i in range(per_block):
                    count = width // per_block + int(i < width % per_block)
                    logits = self.masked_logits(x, valid, order+prefix)
                    values, choices = _topk(logits, top_k, temperature, stop_at_eos)
                    del logits
                    confidence = values[..., 0] - torch.logsumexp(values, -1)
                    ranking = confidence.argsort(dim=1, descending=True, stable=True)
                    chosen = ranking[:, :count]
                    preview = (state.scatter(1, order, choices[..., 0])
                               if predict_neighbors or observe_predictions is not None else None)
                    positions = order.gather(1, chosen)
                    order = order.gather(1, ranking[:, count:])
                    ix = chosen.unsqueeze(-1).expand(-1, -1, top_k)
                    commit(values.gather(1, ix), choices.gather(1, ix), positions, preview)
                if stop_at_eos:
                    finished |= (state[:, offset:offset+width] >= ORDINARY).any(-1)
                    if finished.all():
                        break

        indices = torch.arange(n, device=self.device)
        lengths = torch.where(state >= ORDINARY, indices[None], n).min(dim=1).values
        return Output(state, kl, nll, lengths, calls, computed)

    def generate(self, rows, *, batch_size=4, chat=True, system=SYSTEM, seed=42, **options):
        """Yield JSON-serializable records. seconds is amortized wall time per row."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        for i in range(0, len(rows), batch_size):
            group = rows[i:i+batch_size]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            strings = [chat_text(r["prompt"], system) if chat else r["prompt"] for r in group]
            prompts = [e.ids for e in self.tokenizer.encode_batch(strings, add_special_tokens=False)]
            draw = self.sample(prompts, seed=seed+i, **options)
            visible = [seq[:k] for seq, k in zip(draw.ids.tolist(), draw.lengths.tolist(), strict=True)]
            texts = self.tokenizer.decode_batch(visible, skip_special_tokens=False)
            elapsed = time.perf_counter() - start
            for row, ids, text in zip(group, visible, texts, strict=True):
                yield dict(source=row["source"], prompt=row["prompt"], completion=text,
                           n_tokens=len(ids), seconds=elapsed/len(group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompts", type=Path, help="JSONL records with source and prompt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--completion", action="store_true", help="Use raw prefixes instead of chat")
    args = parser.parse_args()
    model = Qwen3.load(args.checkpoint, device=args.device)
    rows = [json.loads(s) for s in args.prompts.read_text().splitlines()]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        for record in model.generate(
            rows, batch_size=args.batch_size, chat=not args.completion,
            max_new_tokens=args.max_new_tokens, steps=args.steps, block_size=args.block_size,
            seed=args.seed, temperature=args.temperature, top_k=args.top_k,
        ):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
