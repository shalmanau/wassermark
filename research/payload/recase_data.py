"""Reproduce the canonicalization audit and freeze S1d internal views."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.assignment import design
from research.semantic.prepare import m30k
from wassermark.minilm import MiniLM
from . import canonical_data as base
from .pilot import load as old_arrays
from .recase import GSD_SHA, VIEWS, letters, likely_german, load_nouns, restored


HELD = 256
CONFIRM = ("C", "FP", "FPN")


def source_deu(corpus, source):
    """Open DE only after the S1d development gate. Keep entire accepted groups."""
    seen = {base.key(t) for _, obj in m30k(corpus, "val") for t in obj.values()}
    for _, previously, _ in base.heldout(corpus, source):
        for arr in previously.values():
            seen.update(base.key(t) for t in arr.flat)
    seen.discard("")
    expected = json.loads((base.IDS / "deu.json").read_text())
    path = source / "deu.jsonl"
    if base.sha(path) != expected["sha256"]:
        raise ValueError("the archived DE texts changed")
    lines = path.read_text().splitlines()
    order = design.row_order("deu", len(lines)).reshape(-1, base.N)
    groups, accepted, rejected = [], [], []
    for j in range(len(order)//2, len(order)):
        rows = [json.loads(lines[i]) for i in order[j]]
        names = {base.key(s) for row in rows for s in row[2:]} - {""}
        if names & seen:
            rejected.append(j)
            continue
        seen.update(names)
        groups.append(rows)
        accepted.append(j)
        if len(groups) == HELD:
            break
    if len(groups) < HELD:
        raise ValueError("insufficient disjoint groups")
    data = {col: np.asarray([[record[k] for record in group] for group in groups], dtype=object)
            for k, col in ((2, "en"), (3, "de"))}
    return data, dict(inputs=expected, count=HELD, group_indexes=accepted,
                      overlap_rejections=rejected, source_rows_sha256=design.digest(order[accepted]))


def original(corpus, cache, raw, model):
    """Compare every canonical string and independently recompute 64 items per side."""
    texts, info = base.pilot(corpus)
    initial = old_arrays(raw)
    cache, meta = base.prepare(texts, info, cache / "pilot")
    old, checks, elapsed = {}, {}, 0.0
    encoder = MiniLM(model)
    for lang in texts:
        refs = initial[lang].reshape(-1, 384)
        words = [letters(s) for s in texts[lang].flat]
        if words != [base.key(s) for s in texts[lang].flat]:
            raise ArithmeticError(f"independent Unicode extraction mismatch in {lang}")
        errors = []
        for j, (s, direct) in enumerate(zip(texts[lang].flat, words, strict=True)):
            canonical = cache.encode(direct)
            if j < 64:
                tic = time.process_time()
                err = [np.max(np.abs(encoder.encode(s)-refs[j])),
                       np.max(np.abs(encoder.encode(direct)-canonical))]
                elapsed += time.process_time() - tic
                errors.append(err)
            for target, v in ((s, refs[j]), (direct, canonical)):
                if target in old and not np.array_equal(old[target], v):
                    raise ArithmeticError("identical encoder inputs have different vectors")
                old[target] = v
        maximum = np.max(errors, axis=0).tolist()
        if max(maximum) > 1e-6:
            raise ArithmeticError(f"MiniLM cache mismatch on {lang}: {maximum}")
        checks[lang] = dict(rows=len(words), repeated=len(errors),
                            raw_max_error=maximum[0], canonical_max_error=maximum[1])
    meta.update(cache_checks=checks, cache_check_cpu_s=elapsed)
    return {k: texts[k] for k in ("en", "de")}, meta, old, encoder


def render_inputs(data, vocab, phrases, views):
    variants, diagnostics = {}, {}
    for lang in ("en", "de"):
        input_texts = data[lang]
        plain = [base.key(t) for t in input_texts.flat]
        diagnostics[lang] = dict(phrases=len(plain), unique=len(set(plain)),
                                 overlap_train=sum(t in phrases for t in plain),
                                 language_positive=sum(likely_german(t.split()) for t in plain))
        if not all(plain):
            raise ValueError("empty word sequence: count explicitly as an abstention before analysis")
        for view in views:
            values = [restored(t, view, vocab) for t in input_texts.flat]
            variants[lang, view] = np.asarray(values, dtype=object).reshape(input_texts.shape)
        changes = Counter()
        for low, restored_s in zip(plain, variants[lang, "FPN"].flat, strict=True):
            flags = [a != b for a, b in zip(low.split(), restored_s.rstrip(".").split(), strict=True)]
            changes["noun_tokens"] += sum(flags[1:])
            changes["rows_with_noun_change"] += any(flags[1:])
            changes["word_count"] += len(flags)
        diagnostics[lang].update(changes)
    return variants, diagnostics


def encode(data, destination, model, old, encoder):
    names = list(dict.fromkeys(t for arr in data.values() for t in arr.flat if t not in old))
    digest = hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest()
    directory = destination / ("extra-" + digest[:16])
    directory.mkdir(exist_ok=True, parents=True)
    stats = dict(extra_ordered_sha256=digest, new=len(names), cpu_s=0.0, wall_s=0.0)
    for start in range(0, len(names), base.STEP):
        part = names[start:start+base.STEP]
        path = directory / f"part-{start:06}.npz"
        if not path.exists():
            if encoder is None:
                encoder = MiniLM(model)
            t, w = time.process_time(), time.perf_counter()
            vectors = np.stack([encoder.encode(s) for s in part])
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp, vectors=vectors, cpu_s=time.process_time()-t, wall_s=time.perf_counter()-w)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as pack:
            matrix = pack["vectors"]
            if matrix.shape != (len(part), 384) or not np.allclose(
                    np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5):
                raise ValueError("unexpected MiniLM vector")
            stats["cpu_s"] += float(pack["cpu_s"])
            stats["wall_s"] += float(pack["wall_s"])
            old.update(zip(part, matrix, strict=True))
        if start % (4*base.STEP) == 0 or start+base.STEP >= len(names):
            print(destination.name, min(start+base.STEP, len(names)), "/", len(names),
                  round(stats["cpu_s"], 2), "CPU s", flush=True)
    for (lang, view), texts in data.items():
        out = np.stack([old[t] for t in texts.flat]).reshape(*texts.shape, 384)
        temp = destination / f"{lang}-{view}.partial.npy"
        np.save(temp, out, allow_pickle=False)
        temp.replace(destination / f"{lang}-{view}.npy")
    return stats


def prepare(args):
    root = args.cache / "s1d"
    root.mkdir(exist_ok=True, parents=True)
    vocab, phrases = load_nouns(root)
    if args.deu:
        gate = json.loads(args.gate.read_text())
        if not gate["continue"]:
            raise ValueError("S1d did not pass development gate")
        data, info = source_deu(args.corpus, args.deu)
        dest, views, old, encoder = root / "deu", CONFIRM, {}, None
    else:
        data, info, old, encoder = original(args.corpus, args.cache, args.raw, args.model)
        dest, views = root / "pilot", (*VIEWS, "raw")
        print("Audit", info["cache_checks"], flush=True)
    variants, diagnostics = render_inputs(data, vocab, phrases, views)
    extra = encode(variants, dest, args.model, old, encoder)
    info.update(views=views, diagnostics=diagnostics, gsd_sha256=GSD_SHA,
                vocabulary=len(vocab), gsd_sentences_unique=len(phrases), extra=extra,
                vector_sha256={p.name: base.sha(p) for p in sorted(dest.glob("*.npy"))})
    base.save(dest / "views.json", info)
    print("S1d", dest.name, len(vocab), "nouns", diagnostics, flush=True)


def matrices(folder):
    record = json.loads((folder / "views.json").read_text())
    arrays = {}
    for name in record["views"]:
        for lang in ("en", "de"):
            path = folder / f"{lang}-{name}.npy"
            if base.sha(path) != record["vector_sha256"][path.name]:
                raise ValueError("changed S1d views")
            arrays[lang, name] = np.load(path, mmap_mode="r", allow_pickle=False)
    return arrays, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("raw", type=Path, help="original Multi30K pilot vectors")
    parser.add_argument("model", type=Path)
    parser.add_argument("--deu", type=Path, help="After pilot gate only. Original H5c jsonl directory")
    parser.add_argument("--gate", type=Path, default=base.HERE / "results" / "recase_pilot.json")
    prepare(parser.parse_args())
