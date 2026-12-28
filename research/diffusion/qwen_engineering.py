"""Audit saved Q1 pilot outputs using Qwen BPE without generating any new text."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from tokenizers import Tokenizer

FILES = {
    "ar": ("Qwen3-0.6B", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "mdlm": ("Qwen3-0.6B-diffusion-mdlm-v0.1", "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0"),
}
PRINTABLE = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
EXTRA = {b: i for i, b in enumerate(sorted(set(range(256)) - PRINTABLE), 256)}
BYTE_ALPHABET = tuple(chr(EXTRA.get(b, b)) for b in range(256))


def upper_bound(text, n, vocab, width):
    """Conservative excess-trigram rate over *all* n-token BPE segmentations.

    An actual duplicate triple implies that its bytes have occurred earlier.
    The converse need not hold. Retaining only the last three boundary
    offsets is sufficient for maximizing this relaxed additive objective.
    """
    if n < 3:
        return 0.
    if "\ufffd" in text:
        return 1.
    raw = "".join(BYTE_ALPHABET[b] for b in text.encode("utf-8"))
    size = len(raw)
    ends = [[j for j in range(i+1, min(i+width, size)+1) if raw[i:j] in vocab]
            for i in range(size)] + [[]]
    shortest = [0] * (size+1)
    for i in reversed(range(size)):
        shortest[i] = 1 + min((shortest[j] for j in ends[i]), default=size)
    states = {(0, 0, 0): 0}
    for t in range(1, n+1):
        next_states = {}
        for (i, j, k), value in states.items():
            for end in ends[k]:
                if not shortest[end] <= n-t <= size-end:
                    continue
                score = value + int(t >= 3 and raw.find(raw[i:end]) < i)
                state = (j, k, end)
                next_states[state] = max(score, next_states.get(state, -1))
        states = next_states
    if not states:
        raise ValueError("No BPE segmentation matches the reported length")
    return max(states.values()) / (n-2)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(re.findall(r"[^_\W]+", unicodedata.normalize("NFKC", text).casefold()))


def audit(rows, sources, tok):
    if len(rows) != 24 or any(r[k] != s[k] for r, s in zip(rows, sources, strict=True)
                             for k in ("source", "prompt", "answer")):
        raise ValueError("Unexpected rows or changed ordering")
    repeats, bounds = [], []
    vocab = tok.get_vocab(with_added_tokens=False)
    if len(vocab) != 151643:
        raise ValueError("Expected the pinned ordinary vocabulary")
    width = max(map(len, vocab))
    bad_lengths = changed = special = nonempty = ended = reference = 0
    for row in rows:
        text = row["completion"]
        ids = tok.encode(text, add_special_tokens=False).ids
        triples = list(zip(ids, ids[1:], ids[2:]))
        repeats.append(1-len(set(triples))/len(triples) if triples else 0.)
        bounds.append(upper_bound(text, row["n_tokens"], vocab, width))
        bad_lengths += not 0 <= row["n_tokens"] <= 48
        changed += (row["n_tokens"] != len(ids))
        special += any(token >= 151643 for token in ids)
        nonempty += bool(normalize(text))
        ended += row["n_tokens"] < 48
        ref = normalize(row["answer"])
        reference += bool(ref) and f" {ref} " in f" {normalize(text)} "
    mean = sum(repeats)/len(rows)
    bound = sum(bounds) / len(rows)
    return dict(n=len(rows), source_order_verified=True, invalid_lengths=bad_lengths,
                retokenized_length_changes=changed, contains_special=special,
                nonempty=nonempty, ended=ended, answer_present=reference,
                total_tokens=sum(r["n_tokens"] for r in rows),
                mean_repeat3_bpe_retokenized=mean, with_repeat3_bpe=sum(r > 0 for r in repeats),
                max_repeat3_bpe=max(repeats),
                upper_bound_mean_original_repeat3=bound,
                original_repeat_gate_certified=bound <= .10,
                passes_text_gate=(not bad_lengths and not special and nonempty >= 22 and ended >= 18 and mean <= .10))


def main(args):
    record = json.loads((Path(__file__).parent.parent / "qwen/sources.json").read_text())
    if digest(args.tune) != record["files"]["tune"]["sha256"]:
        raise ValueError("Use the pinned tune file")
    refs = [json.loads(s) for s in args.tune.read_text().splitlines()][:24]
    result = {"tune_sha256": digest(args.tune), "stats_sha256": digest(args.run / "stats.json")}
    for family, (name, sha) in FILES.items():
        path = args.models / name / "tokenizer.json"
        if digest(path) != sha:
            raise ValueError("Wrong tokenizer")
        src = args.run / f"{family}.jsonl"
        rows = [json.loads(s) for s in src.read_text().splitlines()]
        metrics = audit(rows, refs, Tokenizer.from_file(str(path)))
        metrics.update(tokenizer_sha256=sha, sample_sha256=digest(src))
        result[family] = metrics
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tune", "models", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    main(p.parse_args())
