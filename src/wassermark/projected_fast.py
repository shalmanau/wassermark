"""Blind projected races on revealed Fast prefixes or the final OPUS decoder."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
import torch

from . import qwen25 as fast
from .projected_race import compete, next_codes, weighted_choice


class PrefixChoice:
    def __init__(self, race, number, seed):
        self.race = race
        self.number = number
        self.rng = np.random.default_rng(seed)
        self.used = set()

    def choose(self, scores, positions, generated):
        """Reveal slots in natural order within the same diffusion step."""
        chosen = []
        for logits, pos in zip(scores, positions, strict=True):
            prefix = generated[:pos].tolist()
            ready = all(i < fast.PAD for i in prefix)
            values = logits[:fast.END+1].float().clone()
            values[fast.START] = -torch.inf
            conf = float(values.softmax(-1).amax())
            temp = .5+.4*np.clip((.90-conf)/.35,0.,1.) if ready else .5
            v, t = values.topk(64)
            prob = softmax(v.cpu().numpy().astype(float)/temp)
            if ready and not getattr(self.race, "plain", False):
                idx, codes = next_codes(self.race,prefix,t.tolist())
                j, _ = compete(prob,codes,idx,self.number,self.race,self.used,self.rng)
            else:
                j = weighted_choice(prob,self.rng)
            word = int(t[j])
            generated[pos] = word
            chosen.append(word)
        return torch.as_tensor(chosen,device=generated.device,dtype=torch.long)

    def translator(self, tokenizer):
        """Override only the sampling decision in one final translation pass."""
        from transformers import LogitsProcessor, LogitsProcessorList
        state = self
        special = set(tokenizer.all_special_ids)

        class PerWord(LogitsProcessor):
            def __call__(self,input_ids,scores):
                if scores.shape[0]!=1:
                    raise ValueError('single translation expected')
                val, idx = scores[0].topk(32)
                p = softmax(val.cpu().numpy().astype(float)/.68)
                candidates = idx.tolist()
                if getattr(state.race, "plain", False):
                    # Same support and temperature, no watermark-dependent decision.
                    j = weighted_choice(p, state.rng)
                else:
                    head = input_ids[0].tolist()
                    def read(ids):
                        s = tokenizer.decode(ids, skip_special_tokens=True)
                        return state.race.ids(s)
                    base = read(head)
                    n = len(base)
                    codes = []
                    for i,tok in enumerate(candidates):
                        if tok in special or p[i]<1.e-10:
                            codes.append(None)
                            continue
                        v = read(head+[tok])
                        codes.append(v[n] if len(v)>n and v[:n]==base else None)
                    j,_ = compete(p,codes,state.race.address(base),state.number,state.race,state.used,state.rng)
                out = torch.full_like(scores,-torch.inf)
                out[0,candidates[j]]=0
                return out
        return LogitsProcessorList([PerWord()])
