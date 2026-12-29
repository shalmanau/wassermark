"""Deterministic local vectors from S47-B. Raw WMT data and vectors stay outside git."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from wassermark.minilm import MiniLM

ARTICLES_SHA = "959741e469d07cdb2897876752f96ea4135b2309e71832bfd9e9e77ba7a0f16f"
FEATURES = ("focus", "slope", "mean")


def normalized_or(a, default):
    a = np.asarray(a, float)
    norm = np.linalg.norm(a)
    return a/norm if norm > 1e-8 else default


def hidden(model, text):
    tok = model.tokenizer.encode(text)
    scores = {
        "input_ids": np.asarray([tok.ids], dtype=np.int64),
        "attention_mask": np.asarray([tok.attention_mask], dtype=np.int64),
        "token_type_ids": np.asarray([tok.type_ids], dtype=np.int64),
    }
    return model.session.run(["last_hidden_state"], scores)[0][0]


def describe(model, text):
    states = hidden(model, text)
    mean = normalized_or(states.mean(axis=0), None)
    if mean is None:
        raise ValueError("Degenerate MiniLM embedding")
    n = len(states) - 2
    slope = mean
    if n > 1:
        weights = np.cos(np.pi * (np.arange(n) + .5)/n)
        slope = normalized_or(weights @ states[1:-1], mean)
    words = text.split()
    count = (3 * len(words) + 4)//5
    initial, final = " ".join(words[:count]), " ".join(words[-count:])
    focus = mean
    if initial != final:
        focus = normalized_or(model.encode(initial).astype(float)-model.encode(final), mean)
    return np.stack((focus, slope, mean))


def embed(model, items):
    mapping = {}
    for sentence in np.asarray(items).flat:
        sentence = str(sentence)
        if sentence not in mapping:
            mapping[sentence] = describe(model, sentence)
    return np.stack([mapping[s] for s in np.asarray(items).flat]).reshape(*np.shape(items), 3, 384)


def from_wmt(source):
    articles = (source/"articles.json").read_bytes()
    if hashlib.sha256(articles).hexdigest() != ARTICLES_SHA:
        raise ValueError("Unknown WMT-23 corpus")
    en = [article["en"] for article in json.loads(articles)]
    inputs = list(dict.fromkeys(text for story in en for sentences in story for text in sentences))
    inputs.sort(key=len)
    channel = json.loads((source/"translation.json").read_bytes())
    encoded = json.dumps(inputs, ensure_ascii=False).encode()
    if hashlib.sha256(encoded).hexdigest() != channel["header"]["inputs_sha256"]:
        raise ValueError("Misaligned translation cache")
    mt = dict(zip(inputs, channel["outputs"], strict=True))
    return np.stack([np.asarray(en),
                     np.asarray([[[mt[s] for s in row] for row in story] for story in en])], axis=-1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("minilm", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    pairs = from_wmt(args.cache)
    if pairs.shape != (8, 12, 4, 2):
        raise ValueError(pairs.shape)
    vectors = embed(MiniLM(args.minilm), pairs)
    np.savez_compressed(args.out, vectors=vectors,
                        translations=hashlib.sha256((args.cache/"translation.json").read_bytes()).hexdigest())
    print(vectors.shape)
