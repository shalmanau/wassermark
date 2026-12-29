"""Experimental synchronized Fast batches. No model loads or service integration.

A prompt contains at least one full block. Per-row samplers use exactly the
scalar Fast interface. Trace content is returned in memory only when requested.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from wassermark.qwen25 import BLOCK, START, END, MASK, PAD, padding_plan

SUBBLOCK = 8
THRESHOLD = .90


@dataclass
class BatchResult:
    ids: list[list[int]]
    physical_forwards: int
    row_forwards: list[int]
    # Per row: (local forward, slot, open prefix, token), incl. hidden EOS.
    traces: list[list[tuple[int,int,bool,int]]] | None


@torch.inference_mode()
def batched_fast(net, prompts, policies, limit, *, trace=False):
    """Decoding-only batch. Call with one independent policy per prompt."""
    size = len(prompts)
    if not size or len(policies)!=size or len({id(p) for p in policies})!=size:
        raise ValueError('one distinct sampler per nonempty prompt required')
    if min(map(len,prompts))<BLOCK:
        raise ValueError('at least one full prompt block required in every row')
    if BLOCK!=32 or not isinstance(limit,int) or limit<1:
        raise ValueError('incompatible Fast profile')
    ids,past,pads,ends = padding_plan(prompts,limit,net.device)
    starts = ends.tolist()
    host = [[MASK]*limit for _ in prompts]
    frontier = [0]*size
    done = [False]*size
    columns = torch.arange(ids.size(1),device=ids.device)
    cache = None
    physical = 0
    forwards = [0]*size
    logs = [[] for _ in prompts] if trace else None

    def observe(i):
        forwards[i] += 1
        policies[i].forward_done(net.device)

    def choose(i, scores, pos):
        row = host[i]
        if done[i] or not 0<=pos<limit or row[pos] != MASK:
            raise RuntimeError('invalid slot')
        token = int(policies[i].draw(scores,pos,row[:pos]))
        if token<0 or (token>=PAD and token not in (END,PAD)):
            raise ValueError('illegal token chosen by the sampler')
        if logs is not None:
            logs[i].append((forwards[i],pos,frontier[i]==pos,token))
        row[pos] = token
        ids[i,starts[i]+pos] = token
        j = frontier[i]
        while j<limit and row[j]<PAD:
            j += 1
        frontier[i] = j
        done[i] = j==limit or row[j] in (END,PAD)

    def finalize(lo,hi):
        nonlocal cache, physical
        scores,cache = net.block_logits(ids[:,lo:hi],pads,columns[hi-lo-1:hi-lo],
                                        cache=cache,update=True)
        physical += 1
        for i in range(size):
            if done[i]:
                continue
            observe(i)
            pos = hi-starts[i]
            if 0<=pos<limit:
                choose(i,scores[i,0],pos)

    finalize(0,past)
    for start in range(past,ids.size(1),BLOCK):
        if all(done):
            break
        block = ids[:,start:start+BLOCK]
        for j in range(0,BLOCK,SUBBLOCK):
            if all(done):
                break
            select = (columns[j:j+SUBBLOCK]-1).clamp_min(0)
            for _ in range(SUBBLOCK):
                slots = {}
                for i in range(size):
                    if done[i]:
                        continue
                    base = start+j-starts[i]
                    candidates = [s for s in range(SUBBLOCK) if 0<=base+s<limit and host[i][base+s]==MASK]
                    if candidates:
                        slots[i] = (base,candidates)
                if not slots:
                    break
                scores,_ = net.block_logits(block,pads,select,cache=cache)
                physical += 1
                values = scores[:,:,:END+1].float().clone()
                values[:,:,START] = -torch.inf
                confident = (values.softmax(dim=-1).amax(dim=-1)>THRESHOLD).tolist()
                del values
                for i,(base,candidates) in slots.items():
                    observe(i)
                    for s in candidates:
                        if s==candidates[0] or confident[i][s]:
                            choose(i,scores[i,s],base+s)
                            if done[i]:
                                break
                del scores
        if start+BLOCK<ids.size(1) and not all(done):
            finalize(start,start+BLOCK)
    if not all(done):
        raise RuntimeError('incomplete answer after processing all blocks')
    return BatchResult([row[:j] for row,j in zip(host,frontier,strict=True)],physical,forwards,logs)
