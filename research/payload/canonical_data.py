"""S1c text-only preparation. Do not write to the original H5c or H1 caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.assignment import design
from research.semantic.prepare import load as load_texts, m30k
from wassermark import live_mark as app
from wassermark.minilm import MiniLM, ASSETS
from .live import COUNT, N, EXPECTED


HERE = Path(__file__).parent
IDS = HERE.parent / "assignment" / "ids"
LANGUAGES = ("rus", "qqp")
SIZE = 512
STEP = 192


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def key(text):
    try:
        return app.canonical_item(text)
    except app.MarkError:
        # Keep such a row in the evaluated list and let the application abstain.
        return ""


def pilot(corpus):
    rows = load_texts(corpus, "pilot")
    checksum = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    if checksum != EXPECTED["inputs_sha256"]:
        raise ValueError("unexpected Multi30K IDs or captions")
    return {lang: np.asarray([s[lang] for _, s in rows[:COUNT*N]], dtype=object).reshape(COUNT, N)
            for lang in ("en", "de", "fr", "alt")}, dict(inputs=EXPECTED, count=COUNT)


def heldout(corpus, source):
    """Use only the evaluation half in the frozen H5c sequence."""
    seen = {key(t) for _, obj in m30k(corpus, "val") for t in obj.values()}
    seen.discard("")
    for lang in LANGUAGES:
        expected = json.loads((IDS / f"{lang}.json").read_text())
        path = source / f"{lang}.jsonl"
        if sha(path) != expected["sha256"]:
            raise ValueError("archived text checksum changed")
        lines = path.read_text().splitlines()
        if len(lines) != expected["pairs"]:
            raise ValueError("unexpected row count")
        order = design.row_order(lang, len(lines)).reshape(-1, N)
        groups = []
        accepted = []
        rejected = []
        for j in range(len(order)//2, len(order)):
            rows = [json.loads(lines[i]) for i in order[j]]
            names = {key(s) for row in rows for s in row[2:]} - {""}
            if names & seen:
                rejected.append(j)
                continue
            seen.update(names)
            groups.append(rows)
            accepted.append(j)
            if len(groups) == SIZE:
                break
        if len(groups) < SIZE:
            raise ValueError("insufficient disjoint groups")
        data = {col: np.asarray([[record[k] for record in group] for group in groups], dtype=object)
                for k, col in ((2, "en"), (3, "trans"))}
        info = dict(inputs=expected, count=SIZE, group_indexes=accepted, overlap_rejections=rejected,
                    source_rows_sha256=design.digest(order[accepted]))
        yield lang, data, info


class Cached:
    def __init__(self, names, matrix):
        self.items = dict(zip(names, matrix, strict=True))

    def encode(self, text):
        if text != key(text):
            raise ValueError("reader did not use the words-only path")
        return self.items[text]


def prepare(data, info, folder, model=None):
    """Encode each canonical string once, without batch-dependent quantization."""
    names = list(dict.fromkeys(key(t) for texts in data.values() for t in texts.ravel()))
    if "" in names:
        names.remove("")
    stamp = dict(ordered_names_sha256=hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest(),
                 assets=ASSETS, unique=len(names), lists=info["count"], step=STEP)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "header.json"
    if file.exists():
        if json.loads(file.read_text()) != stamp:
            raise ValueError("wrong S1c cache")
    elif model is not None:
        save(file, stamp)
    else:
        raise ValueError("prepare the canonical cache first")
    stack = []
    elapsed = wall = 0.0
    encoder = None
    for start in range(0, len(names), STEP):
        subset = names[start:start+STEP]
        path = folder / f"part-{start:06}.npz"
        if not path.exists():
            if model is None:
                raise ValueError(f"missing batch {path}")
            if encoder is None:
                encoder = MiniLM(model)
            t, w = time.process_time(), time.perf_counter()
            vectors = np.stack([encoder.encode(s) for s in subset])
            wall_s, cpu_s = time.perf_counter()-w, time.process_time()-t
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp, vectors=vectors, cpu_s=cpu_s, wall_s=wall_s)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as pack:
            matrix = pack["vectors"]
            if matrix.shape != (len(subset), 384) or not np.allclose(
                    np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5):
                raise ValueError("unexpected canonical vector")
            stack.append(matrix)
            elapsed += float(pack["cpu_s"])
            wall += float(pack["wall_s"])
        if model is not None and (start % (4*STEP) == 0 or start+STEP >= len(names)):
            print(folder.name, min(start+STEP, len(names)), "/", len(names),
                  round(elapsed, 2), "CPU s", flush=True)
    matrix = np.concatenate(stack)
    stamp.update(cpu_s=elapsed, wall_s=wall, vectors_sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
    meta = dict(info, encoding=stamp)
    return Cached(names, matrix), meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--heldout", type=Path,
                        help="After pilot gate only. Original H5c jsonl directory, read-only.")
    args = parser.parse_args()
    if args.heldout:
        for language, texts, index in heldout(args.corpus, args.heldout):
            dest = args.cache / language
            _, manifest = prepare(texts, index, dest, args.model)
            save(dest / "manifest.json", manifest)
    else:
        texts, index = pilot(args.corpus)
        dest = args.cache / "pilot"
        _, manifest = prepare(texts, index, dest, args.model)
        save(dest / "manifest.json", manifest)
