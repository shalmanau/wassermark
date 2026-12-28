"""Experimental fixed-format title mode for the already loaded Fast-dLLM.

Only numbering, separators and item length are predetermined. Every content
token is predicted using the same model, with the list syntax visible inside
the current bidirectional block. This is separate from watermark embedding.
"""
from __future__ import annotations

import re

import torch

from . import qwen25 as fast
from .live_diffusion import LiveDiffusion, _cancel, _choose


def _layout(tok, prompt, prefix, *, count=12, width=4):
    enc = lambda text: tok.encode(text, add_special_tokens=False).ids
    original = enc(prefix)
    if not original or prompt[-len(original):] != original or width < 2:
        raise ValueError("The fixed-list mode needs a numbered assistant prefix")
    items, body = prompt[:-len(original)], []
    for i in range(count):
        items.extend(enc(("\n" if i else "")+str(i+1)+"."))
        body.append(list(range(len(items), len(items)+width)))
        items.extend([fast.MASK]*width)
    items.append(fast.END)
    items.extend([fast.MASK]*(-len(items) % fast.BLOCK))
    return torch.tensor([items]), torch.tensor(body)


def _lexicon(tok):
    """English BPE constraints keep a line intact, including after decoding."""
    mask = torch.zeros((3, fast.END+1), dtype=torch.bool)
    beginnings, middles, endings = [], [], []
    for token, idx in tok.get_vocab().items():
        if idx >= fast.PAD or not re.fullmatch("Ġ?[A-Za-z]+", token):
            continue
        middles.append(idx)
        if token.startswith("Ġ") and token[1].isupper():
            beginnings.append(idx)
        if token not in {"Ġof", "Ġin", "Ġto", "Ġand", "Ġthe", "Ġa", "Ġan", "Ġfor", "Ġwith", "Ġon"}:
            endings.append(idx)
    if not beginnings:
        raise ValueError("Use the pinned Qwen BPE vocabulary")
    for row, indices in enumerate((beginnings, middles, endings)):
        mask[row, indices] = True
    return mask


class TitleDiffusion(LiveDiffusion):
    """Opt-in alternative list decoder. Chat and translations are unchanged."""

    @classmethod
    def from_loaded(cls, current):
        obj = cls.__new__(cls)
        obj.net, obj.to_en, obj.to_ru = current.net, current.to_en, current.to_ru
        return obj

    @torch.inference_mode()
    def _sample(self, prompt, prefix, limit, seed, progress, cancelled, *,
                temperature=.2, threshold=.7, subblock=8, shift=None):
        if not prefix:
            return super()._sample(prompt, prefix, limit, seed, progress, cancelled,
                                   temperature=temperature, threshold=threshold, subblock=subblock,
                                   shift=shift)
        _cancel(cancelled)
        tok = self.net.tokenizer
        x, body = _layout(tok, prompt, prefix)
        if not hasattr(self, "_allowed"):
            self._allowed = _lexicon(tok)
        roles = torch.ones(x.shape[1], dtype=torch.long)
        roles[body[:, 0]], roles[body[:, -1]] = 0, 2
        rng = torch.Generator(device="cpu").manual_seed(seed)
        pads = torch.zeros(1, dtype=torch.long)
        current = int(body[0, 0]) // fast.BLOCK * fast.BLOCK
        cache = None

        def fill(raw, pending):
            _cancel(cancelled)
            scores = raw[:, :, :fast.END+1].float()
            roles_here = roles[pending]
            scores.masked_fill_(~self._allowed[roles_here], -torch.inf)
            starts = x[0, body[:, 0]]
            prior = starts[starts < fast.PAD].unique()
            if len(prior):
                rows = (roles_here == 0).nonzero().flatten()
                # Reduce costly repetition of the same first word without
                # suppressing the user's topic in the remaining positions.
                scores[0, rows[:, None], prior] -= 2.
            choice, take = _choose(scores, torch.ones_like(scores[..., 0], dtype=torch.bool),
                                   rng, .55, .35)
            x[0, pending[take[0]]] = choice[take]
            seq = x[0, body]
            unresolved = seq.eq(fast.MASK)
            completed = (~unresolved.any(1)).long().cumprod(0).sum().item()
            texts = [tok.decode(row).strip() for row in seq[:completed].tolist()]
            text = "\n".join(f"{i}. {item}" for i, item in enumerate(texts, 1))
            finished = int((~unresolved).sum())
            progress(finished/body.numel(), text)
            _cancel(cancelled)
            return text if finished == body.numel() else None

        def finalize(start, end):
            nonlocal cache
            _cancel(cancelled)
            pos = torch.tensor([end-start-1])
            logits, cache = self.net.block_logits(x[:, start:end], pads, pos, cache=cache, update=True)
            if (body == end).any():
                return fill(logits, torch.tensor([end]))
            return None

        if current:
            done = finalize(0, current)
            if done is not None:
                return done
        for start in range(current, x.shape[1], fast.BLOCK):
            for left in range(start, start+fast.BLOCK, subblock):
                slots = body[(body >= left) & (body < left+subblock)]
                for _ in range(len(slots)):
                    _cancel(cancelled)
                    pending = slots[x[0, slots] == fast.MASK]
                    if not len(pending):
                        break
                    if int(pending[0]) == start:
                        raise RuntimeError("The previous block must supply its boundary prediction")
                    raw, _ = self.net.block_logits(x[:, start:start+fast.BLOCK], pads,
                                                   pending-start-1, cache=cache)
                    done = fill(raw, pending)
                    if done is not None:
                        return done
            if start+fast.BLOCK < x.shape[1]:
                done = finalize(start, start+fast.BLOCK)
                if done is not None:
                    return done
        raise RuntimeError("Incomplete title list")
