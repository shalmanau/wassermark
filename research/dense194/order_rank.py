"""Measure existing local ranking features for exact-tree rotations."""

from pathlib import Path
import sys
import json
import torch
from wassermark.meaning_models import Ranker, tokenizer, batch, focus


@torch.inference_mode()
def run(models, file, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tok = tokenizer(models / "tiny2")
    quality = Ranker(models / "tiny2")
    quality.restore(models / "rank.safetensors")
    quality.eval()
    rows = list(map(json.loads, file.read_text().splitlines()))
    views = sorted((len(s), i, focus(s, t, 0)) for i, (*_, s, t, h) in enumerate(rows))
    with out.open("w") as stream:
        for j in range(0, len(views), 24):
            part = views[j : j + 24]
            fr = [r for _, _, r in part]
            u, v = quality(*batch(tok, fr, "cpu")).chunk(2)
            for (_, i, r), f, g in zip(part, u.tolist(), v.tolist()):
                print(json.dumps([i, f, g]), file=stream)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
