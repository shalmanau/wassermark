"""One statistical key over the positions of the retyped Qwen token sequence."""
from __future__ import annotations

import hashlib
import math
import struct

from scipy.special import gammaincc

from .wordcode import MIN_WORDS, lexical_text, words


class ProjectedRace:
    def __init__(self, tokenizer, key: bytes):
        self.tok = tokenizer
        if not isinstance(key,bytes) or len(key) != 32:
            raise ValueError('expected 32 bytes')
        self.key = key

    def uniform(self, position, token_id):
        # 52 random bits with midpoints strictly inside (0,1).
        raw = hashlib.blake2b(struct.pack('<II', position, token_id),
                              key=self.key, digest_size=8).digest()
        return ((int.from_bytes(raw, 'little') >> 12)+.5) * 2.**-52

    def ids(self, text):
        return self.tok.encode(lexical_text(text), add_special_tokens=False).ids

    def address(self, prefix):
        """Stable interface for position-based and local methods."""
        return len(prefix)

    def matches(self, ids, seen):
        return sum(i < len(ids) and ids[i] == v for i, v in seen.items())

    def detect(self, text):
        ids = self.ids(text)
        count = len(words(text))
        n = len(ids)
        u = [self.uniform(i,v) for i,v in enumerate(ids)]
        s0 = -math.fsum(math.log(t) for t in u)
        s1 = -math.fsum(math.log1p(-t) for t in u)
        p = min(1., 2*float(gammaincc(n,max(s0,s1)))) if n and count >= MIN_WORDS else 1.
        return dict(count=count, units=n, p=p, guess=int(s1>s0), s0=s0, s1=s1)


def weighted_choice(prob, rng):
    """Index of one categorical draw for a nonzero, possibly unnormalized, vector."""
    import numpy as np
    cum = np.cumsum(prob, dtype=float)
    if not cum.size or not cum[-1] > 0:
        raise ValueError('zero mass')
    return min(len(cum)-1,int(np.searchsorted(cum, rng.random()*cum[-1], side='right')))


def compete(prob, codes, index, bit, race, used, rng):
    """Preserve raw probabilities averaged over fresh rows, including collisions."""
    import numpy as np
    probe = weighted_choice(prob, rng)
    if index in used or codes[probe] is None:
        return probe, None
    groups = {}
    for j,c in enumerate(codes):
        if c is not None and prob[j] > 0:
            groups.setdefault(c,[]).append(j)
    if len(groups) < 2:
        return probe, None
    used.add(index)
    def score(c):
        u = race.uniform(index,c)
        e = -math.log(u) if bit is None or bit else -math.log1p(-u)
        return e / sum(prob[j] for j in groups[c])
    chosen = min(groups,key=score)
    g = groups[chosen]
    return (g[0] if len(g)==1 else g[weighted_choice(np.asarray(prob)[g],rng)]), chosen


def next_codes(race, ids, candidates, vocab=151643):
    """First canonical extension for each possible token, or None if unseen."""
    prefix = race.tok.decode(ids,skip_special_tokens=False)
    base = race.ids(prefix)
    idx = len(base)
    out = []
    for token in candidates:
        if token >= vocab:
            out.append(None)
            continue
        decoded = race.tok.decode(ids+[int(token)],skip_special_tokens=False)
        if decoded.endswith('\ufffd'):
            out.append(None)
            continue
        row = race.ids(decoded)
        out.append(row[idx] if len(row)>idx and row[:idx]==base else None)
    return race.address(base),out


def distribution(logits, recent, temperature=.90, k=64, penalty=1.07):
    """Compute one common distribution for all treatments."""
    import numpy as np
    scores = np.array(logits, dtype=np.float64, copy=True)
    rep = np.unique(np.asarray(recent[-64:],dtype=int))
    if len(rep):
        scores[rep] = np.where(scores[rep] > 0, scores[rep]/penalty, scores[rep]*penalty)
    if not 0 < k <= len(scores) or not 0 < temperature or penalty < 1:
        raise ValueError('invalid sampling parameters')
    top = np.argpartition(-scores,k-1)[:k]
    ids = top[np.lexsort((top,-scores[top]))]
    p = np.exp((scores[ids]-scores[ids[0]]) / temperature)
    return ids,p/p.sum()


def generate_ar(model, race, messages, *, seed, mode, bit, limit=218, temperature=.9, k=64,
                progress=lambda f,t:None, cancelled=lambda:False, length='original', incremental=False):
    """Non-streaming llama.cpp scores, one evaluation per actual output token."""
    import time
    import numpy as np
    from .live_ar import prompt
    from .live_mark import MarkError
    from .prose_token import VOCAB
    if mode not in ('raw','plain','marked') or bit not in (None,0,1):
        raise ValueError('bad mode or bit')
    llm = model.llm
    turns = list(messages[-5:])
    while True:
        prompt_text = prompt(turns,False,instruct=model.model=='ar4',length=length)
        initial = llm.tokenize(prompt_text.encode(),special=True)
        if len(initial)+limit+4 < llm.n_ctx():
            break
        if len(turns)<=2:
            raise MarkError('Запрос слишком длинный. Сократите его.')
        turns = turns[2:]
    project = None
    if incremental and mode=='marked':
        from .projector import QwenProjector
        project = QwenProjector(race)
    rng = np.random.default_rng(seed)
    used = set()
    seen = {}
    output = []
    control_time = 0.
    h = []
    collisions = 0
    start = time.perf_counter()
    first = None
    llm.reset()
    llm.eval(initial)
    for t in range(limit):
        if cancelled():
            raise RuntimeError('cancelled')
        tic = time.perf_counter()
        # llama-cpp-python 0.3.38 only populates .scores when logits_all=True.
        logits = np.ctypeslib.as_array(llm._ctx.get_logits(),shape=(llm.n_vocab(),))
        tokens,p = distribution(logits,(initial+output)[-64:],temperature,k)
        h.append(float(-p @ np.log(np.maximum(p,1e-300))))
        if mode=='plain':
            j = weighted_choice(p,rng)
        else:
            if mode=='marked':
                index,codes = (project(output,tokens) if project is not None
                               else next_codes(race,output,tokens))
                present = [v for v in codes if v is not None]
                collisions += len(present)-len(set(present))
            else:
                index,codes = t,tokens.tolist()
            j,win = compete(p,codes,index,bit,race,used,rng)
            if win is not None:
                seen[index] = win
        token = int(tokens[j])
        control_time += time.perf_counter()-tic
        if token>=VOCAB or token==llm.token_eos():
            break
        output.append(token)
        display = race.tok.decode(output)
        if first is None and display.strip():
            first = time.perf_counter()-start
        progress((t+1)/limit, display.replace('\ufffd',''))
        if t+1 < limit:
            llm.eval([token])
    seconds = time.perf_counter()-start
    text = race.tok.decode(output).strip()
    if '\ufffd' in text or llm.detokenize(output).decode('utf-8','replace').strip()!=text:
        raise MarkError('Нарушена граница кодировки текста.')
    ids = race.ids(text)
    match = race.matches(ids,seen)
    return text,dict(mode=mode, seed=seed, bit=bit, tokens=len(output), seconds=seconds,
                     first=first, sampler=control_time, entropy=float(np.mean(h)),
                     races=len(used), matching=match, raw_collisions=collisions,
                     capped=len(output)==limit)
