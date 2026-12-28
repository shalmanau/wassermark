"""One logit interface for AR and masked diffusion, with a CPU MDLM reader.

The MDLM forward is an independent inference-only implementation for the pinned
OpenWebText checkpoint (Sahoo et al., https://arxiv.org/abs/2406.07524). No
Python code is loaded from a model repository. It uses standard PyTorch SDPA
and the split-half rotary convention of the upstream checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

MDLM_REPO = "kuleshov-group/mdlm-no_flashattn-fp32-owt"
MDLM_REVISION = "60054720485e8aa080d5d2f3eaebafe1b829afb9"
MDLM_SHA256 = "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
# Callback arguments: partial completion, positions being committed, top-k IDs.
Bias = Tensor | Callable[[Tensor, Tensor, Tensor], Tensor] | None


@dataclass
class Sample:
    """All arrays have shape (batch, number of NEW tokens), in text order.

    kl is the KL(q || p) at the visited state, with p and q on the same top-k
    support. base_nll is surprisal there, not external language-model perplexity.
    """

    ids: Tensor
    kl: Tensor
    base_nll: Tensor


class MDLM:
    """Fixed 12-layer, 12-head, time-independent MDLM-OWT checkpoint."""

    mask_id = 50257
    eos_id = 50256
    max_length = 1024
    n_heads = 12

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> MDLM:
        """Read a local safetensors file or its enclosing directory."""
        from safetensors.torch import load_file

        path = Path(path)
        if path.is_dir():
            path /= "model.safetensors"
        return cls(load_file(str(path), device=str(device)))

    def __init__(self, state: dict[str, Tensor]):
        self.w = {k.removeprefix("backbone."): v for k, v in state.items()}
        emb = self.w["vocab_embed.embedding"]
        if emb.shape != (50258, 768) or len(self.w) != 131:
            raise ValueError(f"Expected MDLM-OWT weights, got {len(self.w)} tensors and {emb.shape}")
        self.device = emb.device
        # The model card sets time_conditioning=False. The sinusoid at t=0
        # is [1...1,0...0], so AdaLN parameters are constant across all calls.
        t0 = torch.cat((emb.new_ones(128), emb.new_zeros(128)))
        c = F.silu(self._linear(F.silu(self._linear(t0, "sigma_map.mlp.0")), "sigma_map.mlp.2"))
        self.ada = [
            self._linear(c, f"blocks.{i}.adaLN_modulation").chunk(6) for i in range(12)
        ]
        self.final_ada = self._linear(c, "output_layer.adaLN_modulation").chunk(2)
        theta = torch.outer(
            torch.arange(self.max_length, device=self.device, dtype=emb.dtype),
            self.w["rotary_emb.inv_freq"],
        )
        self.cs, self.sn = theta.cos()[:, None, :], theta.sin()[:, None, :]

    def _linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def _norm(self, x, name, shift, scale):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + ".weight"]) * (1 + scale) + shift

    def _rope(self, v):
        a, b = v.chunk(2, dim=-1)
        cs, sn = self.cs[: v.shape[1]], self.sn[: v.shape[1]]
        return torch.cat((a * cs - b * sn, a * sn + b * cs), dim=-1)

    @torch.inference_mode()
    def __call__(self, ids: Tensor, positions: Tensor | None = None) -> Tensor:
        """Return full logits or just the logits at positions [batch, n]."""
        batch, length = ids.shape
        if length > self.max_length:
            raise ValueError("MDLM-OWT accepts at most 1024 tokens including the prefix")
        x = self.w["vocab_embed.embedding"][ids]
        for i, (s1, m1, g1, s2, m2, g2) in enumerate(self.ada):
            name = f"blocks.{i}."
            h = self._norm(x, name + "norm1", s1, m1)
            q, k, v = self._linear(h, name + "attn_qkv").view(
                batch, length, 3, self.n_heads, -1
            ).unbind(2)
            h = F.scaled_dot_product_attention(
                self._rope(q).transpose(1, 2), self._rope(k).transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2).reshape(batch, length, -1)
            x = x + g1 * self._linear(h, name + "attn_out")
            h = self._norm(x, name + "norm2", s2, m2)
            h = F.gelu(self._linear(h, name + "mlp.0"), approximate="tanh")
            x = x + g2 * self._linear(h, name + "mlp.2")
        if positions is not None:
            x = x.gather(1, positions.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        h = self._norm(x, "output_layer.norm_final", *self.final_ada)
        return self._linear(h, "output_layer.linear")


def _sample_topk(
    logits: Tensor,
    candidates: Tensor,
    completion: Tensor,
    positions: Tensor,
    bias: Bias,
    generator: torch.Generator,
    observe: Callable | None = None,
) -> Sample:
    """Categorical sample with common random numbers across compared arms."""
    raw = logits.float()
    if observe is not None:
        observe(completion, positions, candidates, raw)
    if bias is None:
        shift = 0.0
    elif isinstance(bias, Tensor):
        shift = bias[candidates]
    else:
        shift = bias(completion, positions, candidates)
    log_p = raw.log_softmax(dim=-1)
    log_q = (raw + shift).log_softmax(dim=-1) if bias is not None else log_p
    # Inverse CDF uses the same base rank order, including for different biases.
    q = log_q.exp()
    u = torch.rand((*raw.shape[:-1], 1), generator=generator, device=raw.device)
    ix = (q.cumsum(dim=-1) <= u).sum(-1, keepdim=True).clamp_max(raw.shape[-1] - 1)
    return Sample(
        candidates.gather(-1, ix).squeeze(-1),
        (q * (log_q - log_p)).sum(-1),
        -log_p.gather(-1, ix).squeeze(-1),
    )


def _check_sampling(prompt_ids, n_tokens, top_k, temperature):
    if prompt_ids.ndim != 2 or not prompt_ids.numel() or prompt_ids.dtype != torch.long:
        raise ValueError("Use a nonempty [batch, prefix] LongTensor, with no padding")
    if n_tokens < 1 or top_k < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("n_tokens, top_k and temperature must be positive")


@torch.inference_mode()
def sample_mdlm(
    model: MDLM,
    prompt_ids: Tensor,
    *,
    n_tokens: int = 32,
    steps: int = 16,
    seed: int = 42,
    top_k: int = 64,
    temperature: float = 0.8,
    bias: Bias = None,
    schedule: str = "confidence",
    boundaries: bool = False,
    observe: Callable | None = None,
) -> Sample:
    """Generate fixed-length continuations using parallel irreversibly filled masks.

    In confidence mode, rank unresolved positions by max *base* top-k
    probability. Random mode picks an independent, uniformly shuffled order.
    EOS and MASK are excluded in both modes. All methods share the scheduler
    and the base top-k set at each visited state. With boundaries=True,
    condition on fixed end-of-text markers before and after the document.
    observe, when provided, sees the mutable unmarked state and top-k logits
    before drawing. Copy in the callback if retaining for calibration.
    """
    _check_sampling(prompt_ids, n_tokens, top_k, temperature)
    if not 1 <= steps <= n_tokens or schedule not in {"random", "confidence"}:
        raise ValueError("Use 1 <= steps <= n_tokens and schedule='random' or 'confidence'")
    if top_k > model.eos_id:
        raise ValueError("top_k is larger than the normal vocabulary")
    batch, prefix = prompt_ids.shape
    device = prompt_ids.device
    rng = torch.Generator(device=device).manual_seed(seed)
    x = F.pad(prompt_ids, (0, n_tokens), value=model.mask_id)
    if boundaries:
        x = F.pad(x, (1, 1), value=model.eos_id)
        prefix += 1
    completion = x[:, prefix : prefix + n_tokens]
    kl = torch.empty((batch, n_tokens), device=device)
    nll = torch.empty_like(kl)
    if schedule == "random":
        order = torch.rand((batch, n_tokens), generator=rng, device=device).argsort(-1)
    else:
        order = torch.arange(n_tokens, device=device).expand(batch, -1)
    for step in range(steps):
        count = n_tokens // steps + int(step < n_tokens % steps)
        positions = order[:, :count] if schedule == "random" else order
        logits = model(x, positions + prefix)[..., : model.eos_id]
        values, candidates = logits.topk(top_k, dim=-1)
        values = values.float() / temperature
        if schedule == "confidence":
            confidence = values[..., 0] - torch.logsumexp(values, dim=-1)
            ranking = confidence.argsort(dim=-1, descending=True, stable=True)
            selected = ranking[:, :count]
            positions = order.gather(1, selected)
            order = order.gather(1, ranking[:, count:])
            ix = selected.unsqueeze(-1).expand(-1, -1, top_k)
            candidates, values = candidates.gather(1, ix), values.gather(1, ix)
        else:
            order = order[:, count:]
        draw = _sample_topk(values, candidates, completion, positions, bias, rng, observe)
        completion.scatter_(1, positions, draw.ids)
        kl.scatter_(1, positions, draw.kl)
        nll.scatter_(1, positions, draw.base_nll)
        del logits
    return Sample(completion, kl, nll)


@torch.inference_mode()
def sample_ar(
    model,
    prompt_ids: Tensor,
    *,
    n_tokens: int = 32,
    seed: int = 42,
    top_k: int = 64,
    temperature: float = 0.8,
    bias: Bias = None,
    vocab_size: int = 50256,
    observe: Callable | None = None,
) -> Sample:
    """HF causal model with a KV cache and the same top-k hook as sample_mdlm.

    vocab_size is the count of allowed contiguous IDs starting from zero.
    The default excludes the GPT-2 end-of-text token. This low-level adapter
    assumes prompts are equally long, no padding, and model.eval() was called.
    """
    _check_sampling(prompt_ids, n_tokens, top_k, temperature)
    if top_k > vocab_size:
        raise ValueError("top_k exceeds vocab_size")
    batch = prompt_ids.shape[0]
    rng = torch.Generator(device=prompt_ids.device).manual_seed(seed)
    ids = prompt_ids.new_full((batch, n_tokens), vocab_size + 1)
    kl = torch.empty((batch, n_tokens), device=prompt_ids.device)
    nll = torch.empty_like(kl)
    inputs, cache = prompt_ids, None
    for i in range(n_tokens):
        out = model(input_ids=inputs, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1:, :vocab_size]
        if logits.shape[-1] != vocab_size:
            raise ValueError("vocab_size exceeds model output size")
        values, candidates = logits.topk(top_k, dim=-1)
        pos = prompt_ids.new_full((batch, 1), i)
        draw = _sample_topk(values.float() / temperature, candidates, ids, pos, bias, rng, observe)
        inputs = draw.ids
        ids[:, i : i + 1] = inputs
        kl[:, i : i + 1], nll[:, i : i + 1] = draw.kl, draw.base_nll
    return Sample(ids, kl, nll)
