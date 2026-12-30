"""Experimental, writer-only pairwise fluency orderings for S90."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .pilot import dump
from .review import draw


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Different model file {path}")


def conditional(rows, model, tokenizer):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor

    check(model/"model.bin", "0f225f1bc81bde4f4c0542e091e76e5e5f7312d10d00d5f5be48365a2be2bfc0")
    check(tokenizer, "76927654c70c667e967c8caca165a3bb1311b415316b6aed8037ed5ede86b10e")
    sp = SentencePieceProcessor(model_file=str(tokenizer))
    net = ctranslate2.Translator(str(model), device="cpu", intra_threads=1, compute_type="int8")
    ordered = sorted(rows, key=lambda x: len(x["from"]))
    for i in range(0, len(ordered), 4):
        batch = ordered[i:i+4]
        sources, targets = [], []
        for r in batch:
            x, y = (sp.encode(r[k], out_type=str) for k in ("from", "to"))
            sources.extend((y+["</s>"], x+["</s>"]))
            targets.extend((x, y))  # score_batch appends the target EOS automatically.
        scores = net.score_batch(sources, targets, max_input_length=0)
        if any(s.tokens != t + ["</s>"] for t, s in zip(targets, scores, strict=True)):
            raise ValueError("Unexpected EOS or tokenizer")
        for j, r in enumerate(batch):
            yield r["id"], [sum(scores[2*j+b].log_probs) for b in (0, 1)]


def causal(rows, model):
    import numpy as np
    from llama_cpp import Llama

    check(model, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031")
    net = Llama(model_path=str(model), n_threads=1, n_threads_batch=1,
                n_gpu_layers=0, n_ctx=512, logits_all=True, verbose=False)
    prompt = net.tokenize("Новости.\n".encode(), add_bos=True)
    values = {}
    for r in rows:
        for key in ("from", "to"):
            sample = r[key]
            if sample in values:
                continue
            ids = net.tokenize(sample.encode(), add_bos=False)
            net.reset()
            net.eval(prompt + ids[:-1])
            logits = net.scores[len(prompt)-1:len(prompt)+len(ids)-1]
            if len(logits) != len(ids):
                raise ValueError("Unexpected logit positions")
            lp = logits[np.arange(len(ids)), ids] - np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)) - logits.max(axis=1)
            values[sample] = float(lp.sum())
        yield r["id"], [values[r["from"]], values[r["to"]]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--tokenizer", type=Path, help="Specify the ruT5 tokenizer to use conditional scores")
    cli.add_argument("--sample", action="store_true")
    args = cli.parse_args()
    pairs = [r for r in json.loads(args.pairs.read_bytes()) if r["doc"].startswith("ru-")]
    if args.sample:
        pairs = draw(pairs)
    start = perf_counter()
    it = conditional(pairs, args.model, args.tokenizer) if args.tokenizer else causal(pairs, args.model)
    out = {}
    for name, result in it:
        out[name] = result
        if len(out) % 20 == 0 or len(out) == 1:
            print(len(out), round(perf_counter()-start, 3), flush=True)
    dump(args.output, out)
    print(len(out), round(perf_counter()-start, 3))
