"""Independent calibration diagnostics and P3b transfer inputs. No fitted parameters here."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time
import urllib.request

import numpy as np
import pyarrow.parquet as pq

from research.prose_choice.pilot import load
from research.prose_choice.prepare import split, validate
from wassermark.encoders import MiniEncoder, MINILM

BOOKS = ("https://huggingface.co/datasets/Helsinki-NLP/opus_books/resolve/"
         "1f9f6191d0e91a3c539c2595e2fe48fc1420de9b/de-en/train-00000-of-00001.parquet")
BOOKS_SHA = "46b9e01b233b0c2181bfdf6c56025427fefdab69b00a83591e7a9a3c241e653a"
PANEL = Path(__file__).parent.parent / "passages.json"
LANGS = ("en", "de")


def canonical(s):
    return "".join(c for c in s.lower() if c.isalpha())


def asset_data(asset, root):
    """Preserve complete groups of four; never take individual rows out of a group."""
    panel = validate(json.loads(PANEL.read_text()))
    de, _, _ = load(root, "de")
    held = [*panel.ravel(), *de.ravel()]
    known = {canonical(t) for t in held}
    reserved = set(known)
    raw = json.loads(asset.with_suffix(".json").read_text())
    text = {lang: np.asarray(raw[lang]).reshape(480, 4) for lang in LANGS}
    all_phrases = set()
    indices = []
    audit = {"train": 0, "external": 0, "short_overlap_positions": 0}
    for i in range(480):
        row = np.concatenate((text["en"][i], text["de"][i]))
        group = {canonical(t) for t in row}
        long_text = {canonical(t) for t in row if len(t.split()) >= 6}
        all_phrases.update(group)
        if long_text & reserved:
            audit["external"] += 1
        elif long_text & known:
            audit["train"] += 1
        else:
            audit["short_overlap_positions"] += int(bool(group & known))
            indices.append(i)
            known.update(group)
    audit["kept"] = len(indices)
    audit["excluded_ids"] = sorted(set(range(480)) - set(indices))
    with np.load(asset, allow_pickle=False) as data:
        pairs = tuple(data[lang].reshape(480, 4, 384)[indices].astype(float) for lang in LANGS)
    for arr in pairs:
        if not np.allclose(np.linalg.norm(arr, axis=-1), 1, atol=1e-5):
            raise ValueError("unexpected ASSET encoder norm")
    return pairs, audit, all_phrases | reserved


def book_blocks(root, known, count):
    if count not in (256, 3000):
        raise ValueError("use the prespecified small or full stage")
    path = root / "books.parquet"
    if not path.exists():
        with urllib.request.urlopen(BOOKS, timeout=100) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != BOOKS_SHA:
        raise ValueError("unexpected OPUS Books source")
    data = pq.read_table(path, columns=["translation"], use_threads=False)["translation"].to_pylist()
    blocked = set(known)
    starts = []
    blocks = {lang: [] for lang in LANGS}
    counts = {"bad_structure": 0, "overlap": 0}
    order = np.random.default_rng(5764).permutation(np.arange(0, len(data) - 5, 6))
    for ix in order:
        rows = data[ix:ix+6]
        passage = {lang: split(" ".join(t[lang].strip() for t in rows)) for lang in LANGS}
        if (any(not 4 <= len(s) <= 9 for s in passage.values()) or
                any(not 1 <= len(t.split()) <= 62 for segs in passage.values() for t in segs)):
            counts["bad_structure"] += 1
            continue
        phrases = {canonical(t) for segs in passage.values() for t in segs if len(t.split()) >= 6}
        if phrases & blocked:
            counts["overlap"] += 1
            continue
        starts.append(int(ix))
        blocked.update(phrases)
        for lang in LANGS:
            blocks[lang].append(passage[lang])
        if len(starts) == count:
            break
    if len(starts) != count:
        raise ValueError("too few eligible non-overlapping OPUS blocks")
    return starts, blocks, counts


def additional_pieces(root, model):
    # For DE groups with a split we cannot use the vector of the original unsplit unit.
    de, _, _ = load(root, "de")
    pieces = sorted({s for t in de.ravel() if len(split(t)) > 1 for s in split(t)})
    if not pieces:
        raise ValueError("expected additional German segments")
    t0 = process_time()
    vectors = model.encode(pieces, batch_size=24)
    np.savez_compressed(root / "b_parts.npz", texts=np.array(pieces), vectors=vectors)
    return {"unique_fragments": len(pieces), "cpu_s": process_time() - t0}


def prepare(root, asset, model_path, count):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, audit, known = asset_data(asset, root)
    starts, blocks, counts = book_blocks(root, known, count)
    print("ASSET", audit, "OPUS", counts, flush=True)
    stats = {"minilm": MINILM, "asset": audit, "opus": counts, "count": count}
    model = MiniEncoder(model_path if model_path else MINILM)
    stats["parts"] = additional_pieces(root, model)
    arrays = {}
    for lang in LANGS:
        texts = [t for paragraph in blocks[lang] for t in paragraph]
        unique = list(dict.fromkeys(texts))
        ids = {t: j for j, t in enumerate(unique)}
        sizes = np.array([len(row) for row in blocks[lang]])
        t0 = process_time()
        vecs = model.encode(unique, batch_size=24)
        cost = process_time() - t0
        tokens = [len(t) for t in model.tokenizer(unique, truncation=False)["input_ids"]]
        arrays[lang] = vecs[[ids[t] for t in texts]]
        arrays[f"{lang}_lengths"] = sizes
        stats[lang] = {
            "unique_sentences": len(unique), "all_sentences": len(texts), "cpu_s": cost,
            "over_128": sum(n > 128 for n in tokens), "max_tokens": max(tokens),
            "lengths": np.bincount(sizes, minlength=10).tolist(),
        }
        print("OPUS", lang, stats[lang], flush=True)
    stats["ordered_start_ids_digest"] = hashlib.sha256(json.dumps(starts).encode()).hexdigest()
    np.savez_compressed(root / f"b_books_{count}.npz", starts=np.array(starts), **arrays)
    (root / f"b_books_{count}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--count", type=int, default=256)
    args = p.parse_args()
    prepare(args.root, args.asset, args.model, args.count)

