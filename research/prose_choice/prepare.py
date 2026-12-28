"""Collect the frozen public-domain P3 panel, then cache MiniLM and Marian outputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter, process_time
import urllib.request
from zipfile import ZipFile

import numpy as np

from wassermark.encoders import MINILM, OPUS_DE, MiniEncoder, Translator

DIGEST = {
    "eng-web": "1bb33b7f94b54c8dc57a38c6f105672c8757339915c5ff52e9db10e852338b21",
    "eng-asv": "8924ef74086d572425b1e335f531c7c529a561969e5c851e456b84c2ce6ad858",
    "engBBE":  "0bed8edcb8b3fffc1ca5d02aad2abf511fb01fd76d64614b9ad549deea2bd885",
    "engDBY":  "d32881ff23f4ec80b643085b3dd60e908b74220d432578a06038aac6d6060f6f",
    "engDRA":  "0514372b62691c75566f5d67d7911562b3bea3ed89b86e3eb02ab5d7cd69f467",
    "engylt":  "627d7af1a95d267a8f31f45b279b81385edaa646027a865a2939f0878d1b8533",
}
TAGS = tuple(DIGEST)
BOOKS = "GEN EXO JOS JDG RUT 1SA 2SA 1KI 2KI JON MAT MRK LUK JHN ACT EST DAN".split()
OMIT = {("EXO", 22), ("EXO", 26), ("MAT", 5)}
START = """GEN15:6 GEN44:20 EXO1:17 EXO9:8 EXO12:28 EXO23:27
EXO24:3 JOS3:7 JDG9:9 1SA15:24 1SA31:5 2SA6:2
1KI22:36 2KI13:5 2KI14:12 MAT7:17 MAT9:3 MAT16:12
MAT18:22 LUK19:11 ACT11:15 ACT19:4 ACT21:14 ACT27:31""".split()
END = re.compile(r"""[.!?][“”’\]\)'"]*(?=\s|$)""")
ADDRESS = "https://ebible.org/Scriptures/{}_vpl.zip"


def split(text: str):
    """Key-independent segmentation of a single paragraph, without verse labels."""
    pieces = []
    pos = 0
    for m in END.finditer(text):
        pieces.append(text[pos:m.end()].strip())
        pos = m.end()
    if text[pos:].strip():
        pieces.append(text[pos:].strip())
    return pieces


def is_one(text):
    return (
        6 <= len(text.split()) <= 55
        and len(ends := list(END.finditer(text))) == 1
        and ends[0].end() == len(text)
    )


def fetch(root: Path, tag: str) -> str:
    path = root / (tag + ".zip")
    if not path.exists():
        with urllib.request.urlopen(ADDRESS.format(tag), timeout=80) as response:
            data = response.read()
        path.write_bytes(data)
    with ZipFile(path) as archive:
        if b"public domain" not in archive.read(tag + "_about.htm").lower():
            raise ValueError(f"{tag}: check licensing metadata")
        txt = archive.read(tag + "_vpl.txt")
    if hashlib.sha256(txt).hexdigest() != DIGEST[tag]:
        raise ValueError(f"{tag} has changed since the pilot; use the frozen release")
    return txt.decode("utf8")


def collect(root: Path):
    chapters = defaultdict(lambda: defaultdict(dict))
    for tag in TAGS:
        for line in fetch(root, tag).splitlines():
            m = re.match(r"(\S+) (\d+):(\d+) (.+)", line)
            if m and m[1] in BOOKS and (m[1], int(m[2])) not in OMIT:
                chapters[m[1], int(m[2])][int(m[3])][tag] = m[4].strip()
    selected = {}
    for (book, chapter), rows in chapters.items():
        for start in sorted(rows):
            run = range(start, start + 6)
            if not all(is_one(rows.get(i, {}).get(k, "")) for i in run for k in TAGS[:5]):
                continue
            if not all(next(c for c in rows[start][k] if c.isalpha()).isupper() for k in TAGS[:5]):
                continue
            name = f"{book}{chapter}:{start}"
            selected[name] = [[rows[i][k] for k in TAGS] for i in run]
            break
    return {
        "source": ADDRESS,
        "license": "Public Domain according to the accompanying *_about.htm files",
        "sha256_vpl_txt": DIGEST,
        "version_order": TAGS,
        "chapters": selected,
    }


def validate(panel):
    if (panel["sha256_vpl_txt"] != DIGEST or tuple(panel["version_order"]) != TAGS
            or list(panel["chapters"]) != START):
        raise ValueError("unexpected source or passages")
    texts = np.array(list(panel["chapters"].values()))
    if texts.shape != (24, 6, 6):
        raise ValueError("expected 24 six-sentence passages and six translations")
    seen, dup = set(), 0
    for row in texts.reshape(-1, 6):
        if not all(is_one(t) for t in row[:5]):
            raise ValueError("unclear sentence boundaries")
        normalized = {"".join(c for c in s.lower() if c.isalpha()) for s in row}
        if normalized & seen:
            raise ValueError("source passage leakage")
        seen.update(normalized)
        dup += len(set(row[1:5])) < 4
    if dup != 7:
        raise ValueError("inconsistent duplicate count")
    return texts


def measured(fn, *args, **kwargs):
    wall, cpu = perf_counter(), process_time()
    value = fn(*args, **kwargs)
    return value, {"cpu_s": process_time() - cpu, "wall_s": perf_counter() - wall}


def encode(texts, model):
    unique = list(dict.fromkeys(texts.ravel().tolist()))
    idx = {s: i for i, s in enumerate(unique)}
    enc = MiniEncoder(model)
    table, dt = measured(enc.encode, unique, batch_size=24)
    sizes = [len(t) for t in enc.tokenizer(unique, truncation=False)["input_ids"]]
    vectors = table[[idx[t] for t in texts.ravel()]].reshape(*texts.shape, -1)
    dt.update(n_unique=len(unique), over_128=sum(n > 128 for n in sizes), max_tokens=max(sizes))
    return vectors, dt


def translate(texts, model):
    unique = list(dict.fromkeys(texts.ravel().tolist()))
    model = Translator(model)
    input_ids = model.tokenizer(unique, truncation=False)["input_ids"]
    out, dt = measured(model.translate, unique, batch_size=16, max_new_tokens=96, beams=1)
    if not all(t.strip() for t in out):
        raise ValueError("empty translation; record and review")
    clean = []
    patches = 0
    for text in out:
        text = text.strip()
        if not any(m.end() == len(text) for m in END.finditer(text)):
            text += "."
            patches += 1
        clean.append(text)
    mapping = dict(zip(unique, clean, strict=True))
    y = np.array([mapping[t] for t in texts.ravel()]).reshape(texts.shape)
    dt.update(
        unique_en=len(unique), unique_de=len(set(clean)), terminal_patches=patches,
        over_256=sum(len(ids) > 256 for ids in input_ids),
        multiple_segments=sum(len(split(t)) > 1 for t in y.ravel()),
    )
    return y, dt


def prepare(root: Path, poses: Path, models: Path | None, stage: str):
    root.mkdir(exist_ok=True, parents=True)
    if stage == "data":
        panel = collect(root)
        texts = validate(panel)
        poses.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n")
        print("verified", texts.shape, "unique", len(np.unique(texts)))
        return
    texts = validate(json.loads(poses.read_text()))
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cache = {"panel_sha256": hashlib.sha256(poses.read_bytes()).hexdigest(), "encoder": MINILM}
    src = texts[:, :, :5]
    if stage == "de":
        src, cache["translation"] = translate(src[:, :, 1:], models / "en-de" if models else OPUS_DE)
        cache["translator"] = OPUS_DE
    vectors, cache["embedding"] = encode(src, models / "minilm" if models else MINILM)
    np.savez_compressed(root / f"{stage}.npz", texts=src, vectors=vectors)
    (root / f"{stage}.json").write_text(json.dumps(cache, indent=2) + "\n")
    print(stage, cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("data", "en", "de"))
    parser.add_argument("root", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.panel, args.models, args.stage)

