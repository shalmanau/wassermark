"""H2a-Q. Refit on Qwen, contrast with a lexical transfer of the GPT-2 tables."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import (
    SEEDS, corr, dense_ids, digest, evaluate, fit, paired_scores, token_weights, train_dev, unique_pairs,
)

MODELS = (
    "Qwen3-0.6B", "Qwen3-0.6B-diffusion-mdlm-v0.1", "Qwen2.5-1.5B-Instruct", "Fast_dLLM_v2_1.5B",
)
ORDINARY = 151643


def compare(pairs, tok, new, frozen):
    stats = evaluate(pairs, new, tok)

    def xy(table):
        scores = paired_scores(pairs, table, tok)
        return np.array([scores[key]["h2"] for key in SEEDS])

    a = xy(frozen)
    b = xy(new)

    def r(points):
        return corr(points[:, 0], points[:, 1])

    ra, rb = r(a), r(b)
    rng = np.random.default_rng(907)
    boot = np.empty(500)
    for i in range(len(boot)):
        idx = rng.integers(len(pairs), size=len(pairs))
        boot[i] = (r(b[..., idx]) - r(a[..., idx])).mean()
    return dict(n=len(pairs), refit=stats, transfer_seed_r=ra.tolist(), transfer_mean=float(ra.mean()),
                b_minus_a=float(np.mean(rb-ra)), ci95=np.quantile(boot, [0.025, 0.975]).tolist())


def check_tokenizers(base, root, pairs, new):
    texts = [s for pair in pairs for s in pair]
    expected = dense_ids(texts, base)
    by_model = {}
    ordinary = [base.id_to_token(i) for i in range(ORDINARY)]
    shifts = np.stack([token_weights(new, base, key=key)[:ORDINARY] for key in SEEDS])
    for name in MODELS:
        path = root / name / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        observed = dense_ids(texts, tok)
        table = np.stack([token_weights(new, tok, key=key)[:ORDINARY] for key in SEEDS])
        by_model[name] = dict(
            sha256=digest(path), vocab=tok.get_vocab_size(False), with_special=tok.get_vocab_size(True),
            texts=len(texts), text_mismatches=sum(a != b for a, b in zip(expected, observed, strict=True)),
            vocab_mismatches=sum(tok.id_to_token(i) != value for i, value in enumerate(ordinary)),
            mismatched_shift_count=int(np.sum(table != shifts)),
        )
    return by_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen", "opus", "wmt", "frozen", "tables", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.qwen / MODELS[0] / "tokenizer.json"))
    wmt = [json.loads(s) for s in args.wmt.read_text().splitlines()]
    train, dev = train_dev(args.opus, wmt)
    test = list(unique_pairs(wmt, set(), set()))
    if (len(train), len(dev), len(test)) != (66021, 6587, 2056):
        raise ValueError("Datasets differ from H2a")
    t0 = time.perf_counter()
    report = dict(keys=SEEDS, frozen_sha256=digest(args.frozen), n_train=len(train))
    report.update(fit(train, tok, args.tables))
    print("Fit took", round(time.perf_counter()-t0, 2), "s", flush=True)
    with np.load(args.frozen, allow_pickle=False) as f, np.load(args.tables, allow_pickle=False) as b:
        frozen, new = dict(f), dict(b)
    report["opus"] = compare(dev, tok, new, frozen)
    report["wmt"] = compare(test, tok, new, frozen)
    report["tokenizers"] = check_tokenizers(tok, args.qwen, dev + test, new)
    out = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
