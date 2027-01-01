"""Diagnostic transfer of local lexical judges to new lexemes."""

from __future__ import annotations

from pathlib import Path
import json
from time import perf_counter
import sys
import torch

from wassermark.meaning_models import Ranker, tokenizer, context, batch, transfer_batch
from wassermark.meaning_editor import sentences
from .baselines import dataset


@torch.inference_mode()
def run(models, transfer, inp, file, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tok = tokenizer(models / "tiny2")
    quality = Ranker(models / "tiny2")
    quality.restore(models / "rank.safetensors")
    quality.eval()
    cross = Ranker(models / "tiny2")
    cross.restore(transfer)
    cross.eval()
    docs = {d: list(sentences(s)) for d, s in dataset(inp)}
    rows = list(map(json.loads, file.read_text().splitlines()))
    views = []
    for i, x in enumerate(rows):
        a, b, v = x["start"], x["end"], x["target"]
        frame = next(((o, s) for o, s in docs[x["doc"]] if o <= a < b <= o + len(s)), None)
        if frame is None:
            continue
        off, s = frame
        if not s[a - off : b - off].islower() or len(s) > 1000:
            continue
        a -= off
        b -= off
        t = s[:a] + v + s[b:]
        views.append((len(s), i, (s, t, a, b, a, a + len(v), 1)))
    views.sort()
    tic = perf_counter()
    with out.open("w") as stream:
        for j in range(0, len(views), 24):
            part = views[j : j + 24]
            fr = [r for _, _, r in part]
            u, v = quality(*batch(tok, fr, "cpu")).chunk(2)
            contexts = []
            for s, t, a, b, c, d, k in fr:
                contexts.extend((context(s, a, b, t[c:d]), context(t, c, d, s[a:b])))
            z = cross(*transfer_batch(tok, contexts, "cpu")).view(-1, 2).tolist()
            for (_, i, r), f, g, (a, b) in zip(part, u.tolist(), v.tolist(), z):
                print(json.dumps([i, f, g, a, b]), file=stream)
            if j % 240 == 0:
                stream.flush()
                print(j, round(perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
