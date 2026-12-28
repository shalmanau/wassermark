"""One-slot specialization of Zarya's hybrid draft/verify control, no watermark.

Inputs here have no masks, no padding, and exactly one slot per serial block.
All initial drafts are temperature-sampled at once. Refinements are greedy.
The verification pass uses next-token probabilities of the proposed tokens.
"""
from __future__ import annotations

import time

import torch

from wassermark.zarya import END, MASK, PAD, chat_text


def _initial(scores, temperature, generator):
    if temperature == 0.:
        return scores.argmax(-1)
    # Same categorical law as exp(logit) / (-log(U)) ** temperature.
    u = torch.rand(scores.shape, dtype=torch.float64, device=scores.device, generator=generator)
    return (scores.double()-temperature*torch.log(-torch.log(u))).argmax(-1)


def _extend(verification, proposal, count, threshold, temperature):
    """Retain the accepted prefix and one new token. Check only the suffix."""
    logits = verification[count:-1].float()
    if 0. < temperature < 1.:
        logits = logits / temperature
    p = logits.softmax(-1).gather(1, proposal[count+1:, None]).flatten()
    if not torch.isfinite(p).all():
        raise ValueError('Non-finite verification probability')
    rejected = (p <= threshold).nonzero(as_tuple=True)[0]
    return int(rejected[0]) + count + 1 if len(rejected) else len(proposal)


@torch.inference_mode()
def slotted(net, messages, *, seed, max_new_tokens=64, temperature=.7, slot_size=16,
            token_threshold=.30, use_cache=True):
    """Return accepted tokens and actual forward count. This is a hybrid control."""
    if (slot_size < 1 or max_new_tokens < 1 or max_new_tokens % slot_size
            or not 0 <= token_threshold <= 1 or not 0 <= temperature <= 1):
        raise ValueError('Expected positive whole slots and valid thresholds')
    start = time.perf_counter()
    prompt = net.tokenizer.encode(chat_text(messages, no_thinking=False),
                                  add_special_tokens=False).ids
    if MASK in prompt or len(prompt)+max_new_tokens > 2048:
        raise ValueError('Invalid prompt')
    rng = torch.Generator(device=net.device).manual_seed(seed)
    cache, calls = None, 0
    events, ids = [], []
    eos = False

    def forward(sequence, base):
        nonlocal cache, calls
        x = sequence
        if cache is None:
            prefix = torch.tensor(prompt+ids[:base], device=net.device, dtype=torch.long)
            x = torch.cat((prefix, x))
        elif cache.get_seq_length() != len(prompt)+base:
            raise RuntimeError('Cache contains provisional text')
        result = net.model(input_ids=x[None], past_key_values=cache, use_cache=use_cache,
                           logits_to_keep=slot_size)
        calls += 1
        if use_cache:
            cache = result.past_key_values
        return result.logits[0]

    for base in range(0, max_new_tokens, slot_size):
        proposal = torch.full((slot_size,), MASK, device=net.device, dtype=torch.long)
        count = 0
        while count < slot_size:
            proposal[count:] = MASK
            draft = forward(proposal, base)
            if use_cache:
                cache.crop(len(prompt)+base)
            if count == 0:
                proposal = _initial(draft, temperature, rng)
            else:
                proposal[count:] = draft[count:].argmax(-1)
            verify = forward(proposal, base)
            accepted = _extend(verify, proposal, count, token_threshold,
                               temperature if count == 0 else 1.)
            if not count < accepted <= slot_size:
                raise RuntimeError('Non-increasing verified prefix')
            for token in proposal[count:accepted].tolist():
                events.append(dict(step=calls, position=len(ids), token=token,
                                   ready=True, initial=count == 0))
                if token in (END, PAD):
                    eos = True
                    break
                ids.append(token)
            if eos:
                break
            count = accepted
            if count < slot_size and use_cache:
                cache.crop(len(prompt)+base)
        if eos:
            break
    return dict(text=net.tokenizer.decode(ids), ids=ids, calls=calls, events=events,
                seconds=time.perf_counter()-start, prompt_tokens=len(prompt), eos=eos,
                specials=sum(x >= PAD for x in ids))
