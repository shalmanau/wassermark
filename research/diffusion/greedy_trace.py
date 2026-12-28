"""Q2 clean greedy replay. Never supplies biased logits to either network.

The Q2 adapter remains the actual decoder. A separate observer tracks every
committed ID, including EOS and the invisible masked-diffusion tail.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
import transformers

from research.qwen.prepare import SYSTEM
from research.qwen.q2 import fetch
from wassermark.qwen25 import (
    BLOCK, END, MASK, PAD, START, Qwen25, SOURCES, chat_text, padding_plan, take_slots, visible,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"ar": "Qwen2.5-1.5B-Instruct", "fast": "Fast_dLLM_v2_1.5B"}
MAX_NEW, BATCH, TOP = 48, 4, 64
AR, BOUNDARY, CONFIDENT, FALLBACK = range(4)
FIELDS = ("row", "step", "position", "native", "kind", "p_max", "entropy", "ids", "logits")


def top_indices(logits, native):
    """Canonical top-64, ID ascending at cutoff. Keep actual argmax first."""
    cutoff = np.partition(logits, len(logits)-TOP)[-TOP]
    bigger = np.flatnonzero(logits > cutoff)
    tied = np.flatnonzero(logits == cutoff)
    ids = np.concatenate((bigger, tied[:TOP-len(bigger)]))
    ids = ids[np.lexsort((ids, -logits[ids]))]
    if logits[native] != logits[ids[0]]:
        raise ValueError("Selected ID was not a maximizer")
    if native != ids[0]:
        ids = np.r_[native, ids[ids != native]][:TOP]
    return ids


class TraceQwen(Qwen25):
    def reset_observer(self, prompts, max_new_tokens):
        self.events = []
        self.steps = 0
        self.limit = max_new_tokens
        self.done = [False]*len(prompts)

    def record(self, row, pos, native, kind, logits):
        """Only selected positions reach here. Store no hidden states."""
        raw = logits.detach().float().cpu().contiguous().numpy()
        if self.family == "fast":
            raw = raw[:END+1].copy()
            raw[START] = -np.inf
        ids = top_indices(raw, native)
        p = np.exp(raw.astype(np.float64)-float(raw[native]))
        p /= p.sum()
        good = p > 0
        h = -np.sum(p[good]*np.log(p[good]))
        if not np.isfinite(h) or not np.isfinite(raw[ids]).all():
            raise ValueError("Invalid entropy or top-64")
        self.events.append((row, self.steps, pos, native, kind, p[native], h,
                            ids.astype(np.int32), raw[ids].copy()))

    def validate(self, output, calls):
        if self.steps != calls:
            raise RuntimeError("Missed model call")
        # Reconstruct each emitted token solely from saved commitments.
        rows = [dict() for _ in output]
        for r, _, pos, native, *_ in self.events:
            if pos < 0 or pos in rows[r]:
                raise RuntimeError("Negative or duplicate completion index")
            rows[r][pos] = native
        for r, emitted in enumerate(output):
            recovered = []
            for j in range(self.limit):
                token = rows[r].get(j)
                if token is None:
                    raise RuntimeError("Uncommitted position before stop")
                if token in (END, PAD):
                    break
                if token >= PAD:
                    raise RuntimeError("Unexpected control token")
                recovered.append(token)
            if recovered != emitted:
                raise RuntimeError("Trace/native ID mismatch")
        return output, calls

    @torch.inference_mode()
    def sample_ar(self, prompts, *, max_new_tokens=MAX_NEW):
        self.reset_observer(prompts, max_new_tokens)

        def watch(_module, _args, output):
            self.steps += 1
            scores = output.logits[:, -1]
            for r, raw in enumerate(scores):
                if self.done[r]:
                    continue
                native = int(raw.argmax())
                self.record(r, self.steps-1, native, AR, raw)
                self.done[r] = native in (PAD, END)

        handle = self.model.register_forward_hook(watch)
        try:
            emitted, n = super().sample_ar(prompts, max_new_tokens=max_new_tokens)
        finally:
            handle.remove()
        return self.validate(emitted, n)

    @torch.inference_mode()
    def sample_fast(self, prompts, *, max_new_tokens=MAX_NEW, threshold=.9, subblock=8):
        if threshold != .9 or subblock != 8:
            raise ValueError("Only Q2 settings are defined")
        self.reset_observer(prompts, max_new_tokens)
        self.shadow, _, self.pads, self.ends = padding_plan(prompts, max_new_tokens, self.device)
        cols = torch.arange(self.shadow.size(1), device=self.device)
        self.gen = (cols >= self.ends[:, None]) & (cols < self.ends[:, None]+max_new_tokens)
        emitted, n = super().sample_fast(prompts, max_new_tokens=max_new_tokens,
                                         threshold=threshold, subblock=subblock)
        ids = self.shadow.gather(1, self.ends[:, None] + cols[:max_new_tokens])
        if visible(ids) != emitted:
            raise RuntimeError("Reconstructed final block does not match native decoder")
        return self.validate(emitted, n)

    @torch.inference_mode()
    def block_logits(self, ids, padding, positions, *, cache=None, update=False):
        # cache can be updated in place by the original forward.
        past = 0 if cache is None else cache.get_seq_length()
        end = past+ids.size(1)
        if not torch.equal(ids, self.shadow[:, past:end]) or not torch.equal(padding, self.pads):
            raise RuntimeError("Block state diverged from the Q2 decoder")
        logits, updated = super().block_logits(ids, padding, positions, cache=cache, update=update)
        self.steps += 1
        stops = self.gen & ((self.shadow == END) | (self.shadow == PAD))
        pending = self.gen & (self.shadow == MASK) & (stops.cumsum(-1) == 0)
        if update:
            # At the boundary the final state of the complete block is causal.
            if len(positions) != 1 or int(positions[0]) != ids.size(1)-1:
                raise RuntimeError("Unexpected boundary position")
            raw = logits[:, 0, :END+1].clone()
            raw[:, START] = -torch.inf
            for r in torch.where(pending[:, end])[0].tolist():
                native = int(raw[r].argmax())
                self.record(r, end-int(self.ends[r]), native, BOUNDARY, logits[r, 0])
                self.shadow[r, end] = native
        else:
            if len(positions) != 8 or ids.size(1) != BLOCK:
                raise RuntimeError("Unexpected Q2 subblock")
            j = int(positions[-1])+2-8
            expected = (torch.arange(j, j+8, device=self.device)-1).clamp_min(0)
            if j % 8 or not torch.equal(positions, expected):
                raise RuntimeError("Prediction offset must be one")
            start = past+j
            view = self.shadow[:, start:start+8]
            active = pending[:, start:start+8].any(-1, keepdim=True)
            # A row still filling an earlier gap can also commit positions
            # past a newly seen EOS. These may affect the next forward.
            choice, take = take_slots(logits, (view == MASK) & active, .9)
            for r, k in zip(*torch.where(take), strict=True):
                row, local = int(r), int(k)
                raw = logits[row, local, :END+1].float().clone()
                raw[START] = -torch.inf
                native = int(choice[row, local])
                kind = CONFIDENT if raw.softmax(-1)[native] > .9 else FALLBACK
                self.record(row, start+local-int(self.ends[row]), native, kind, logits[row, local])
            view.copy_(torch.where(take, choice, view))
        return logits, updated


def save_trace(path, events):
    arrays = {name: np.asarray(values) for name, values in
              zip(FIELDS, zip(*events, strict=True), strict=True)}
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".partial").replace(path)


def run(tune, models, out):
    sources = json.loads((ROOT / "research/qwen/sources.json").read_text())
    digest = hashlib.sha256(tune.read_bytes()).hexdigest()
    if digest != sources["files"]["tune"]["sha256"]:
        raise ValueError("This profile is restricted to Q2 tune[:24]")
    rows = [json.loads(s) for s in tune.read_text().splitlines()[:24]]
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, tune_sha256=digest,
                cpu_threads=torch.get_num_threads(), batch=BATCH, max_new_tokens=MAX_NEW,
                top_k=TOP, dtype="float32", system=SYSTEM, families={})
    for family, name in MODELS.items():
        path = fetch(models, name)
        net = TraceQwen.load(path, device="cpu", dtype=torch.float32)
        if net.family != family or net.model.dtype != torch.float32:
            raise ValueError("Checkpoint or precision changed")
        info = dict(revision=SOURCES[name]["revision"], batches=[])
        meta["families"][family] = info
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i+BATCH]
            start = time.perf_counter()
            strings = [chat_text(r["prompt"], SYSTEM) for r in batch]
            prompts = [e.ids for e in net.tokenizer.encode_batch(strings, add_special_tokens=False)]
            method = net.sample_fast if family == "fast" else net.sample_ar
            sequences, calls = method(prompts, max_new_tokens=MAX_NEW)
            texts = net.tokenizer.decode_batch(sequences, skip_special_tokens=False)
            elapsed = time.perf_counter()-start
            label = f"{family}-{i:02d}"
            save_trace(out/(label+".npz"), net.events)
            private = [dict(source=row["source"], completion=t, ids=ids)
                       for row, t, ids in zip(batch, texts, sequences, strict=True)]
            (out/(label+".json")).write_text(json.dumps(private, ensure_ascii=False)+"\n")
            info["batches"].append(dict(offset=i, calls=calls, commitments=len(net.events),
                                        visible=sum(map(len, sequences)), seconds=elapsed,
                                        peak_rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            (out/"stats.json").write_text(json.dumps(meta, indent=2)+"\n")
            print(label, calls, "calls,", len(net.events), "commitments,", round(elapsed, 2), "s", flush=True)
        del method, net
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tune", "models", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
