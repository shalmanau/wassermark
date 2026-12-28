"""Exercise the actual MarkLLM and DMark code on the same signs as our adapters.

Use only the pinned, inspected checkouts listed in protocol.md. This check is
separate from Kaggle and never retrieves or executes code from the network.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from research.diffusion.align import SEEDS, markllm_unigram
from research.diffusion.controls import PackedPairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    opt = parser.parse_args()
    for folder in ("MarkLLM", "dmark"):
        sys.path.insert(0, str(opt.reference / folder))
    from watermark.unigram.unigram import UnigramUtils
    from dmark.watermark.watermark import Watermark
    from dmark.watermark.config import WatermarkConfig
    from dmark.eval.zscore import calculate_zscore

    rng = np.random.default_rng(138)
    size = 50257
    out = dict(unigram_masks=0, unigram_scores=0, dmark_draws=0, dmark_scores=0, predictive_draws=0)
    for key in SEEDS:
        official = UnigramUtils(SimpleNamespace(vocab_size=size, gamma=0.5, hash_key=key))
        table = markllm_unigram(size, key)
        assert np.array_equal(official.mask, table > 0)
        out["unigram_masks"] += 1
        for seq in rng.integers(0, size, size=(20, 32)).tolist():
            z = official.score_sequence(torch.tensor(seq))[0]
            assert np.isclose(z, table[seq].sum() / np.sqrt(len(seq)))
            out["unigram_scores"] += 1

    # Use the same portable bitmap on both sides, decoupling the bias and
    # detection checks from DMark's upstream CUDA-only preprocessing RNG.
    vocab = 251
    for key in SEEDS:
        pair = PackedPairs(vocab, key)
        pair.delta = 1.7
        bits = torch.from_numpy(np.unpackbits(pair.bits)[:vocab**2].reshape(vocab, vocab))
        cfg = WatermarkConfig(vocab_size=vocab, ratio=0.5, delta=pair.delta,
                             key=key, strategy="bidirectional")
        official = Watermark(cfg, SimpleNamespace(
            get_row=lambda i: bits[i], get_col=lambda i: bits[:, i]
        ))
        for use_l, use_r in ((False, False), (False, True), (True, False), (True, True)):
            for _ in range(15):
                prev, nxt = rng.integers(0, vocab, size=2).tolist()
                current = torch.tensor(rng.normal(size=vocab), dtype=torch.float32)
                a = official.apply_once(current, None, prev if use_l else None, None, nxt if use_r else None)
                state = torch.tensor([[prev if use_l else vocab + 1, vocab + 1, nxt if use_r else vocab + 1]])
                shift = pair(state, torch.tensor([[1]]), torch.arange(vocab)[None, None])[0, 0]
                b = (current + shift).argmax().item()
                assert int(a) == b
                out["dmark_draws"] += 1
        for seq in rng.integers(0, vocab, size=(20, 32)).tolist():
            # Score includes exactly the 31 *internal* adjacent pairs.
            z = calculate_zscore(seq[1:], official, [seq[0]])[1]
            assert np.isclose(pair.scores([seq])[0], z)
            out["dmark_scores"] += 1
        # Qwen3 uses provisional top-1 guesses for neighbors inside a block.
        # Exercise all combinations of known and unknown adjacent positions.
        cfg = WatermarkConfig(vocab_size=vocab, ratio=0.5, delta=pair.delta,
                              key=key, strategy="predict-bidirectional")
        predictive = Watermark(cfg, SimpleNamespace(
            get_row=lambda i: bits[i], get_col=lambda i: bits[:, i]
        ))
        extra = np.random.default_rng(5504+key)
        for use_l, use_r in ((False, False), (False, True), (True, False), (True, True)):
            for _ in range(15):
                prev, nxt = extra.integers(0, vocab, size=2).tolist()
                left, cur, right = torch.tensor(extra.normal(size=(3, vocab)), dtype=torch.float32)
                expected = predictive.apply_once(cur, left, prev if use_l else None, right, nxt if use_r else None)
                state = torch.tensor([[prev if use_l else left.argmax().item(), vocab + 1,
                                       nxt if use_r else right.argmax().item()]])
                shift = pair(state, torch.tensor([[1]]), torch.arange(vocab)[None, None])[0, 0]
                assert int(expected) == (cur + shift).argmax().item()
                out["predictive_draws"] += 1
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
