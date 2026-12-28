"""Cross-fitted bilingual lexical directions for a random-key prose tag."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import re
import time

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import (
    N_DEV, N_TRAIN, Ridge, canonical, digest, matrix, standardize, vocabulary,
)

VOCAB = 151643
FIRST = 89100
DATA = "9b0b9580abef16fa28d74d2eeae359844e5ad372ebbfb6f8c8560add85aa69de"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def pairs(path, *, extra=0, offset=0):
    import pyarrow.parquet as pq
    if digest(path) != DATA:
        raise ValueError("Check OPUS-100 en-ru revision")
    source = pq.ParquetFile(path)
    stream = (r["translation"] for b in source.iter_batches(1000, use_threads=False)
              for r in b.to_pylist())
    seen_x, seen_y = set(), set()
    def take(n):
        accepted = []
        for row in itertools.islice(stream, n):
            a, b = canonical(row["en"]), canonical(row["ru"])
            if a in seen_x or b in seen_y or not (5 <= len(a.split()) <= 70 and 5 <= len(b.split()) <= 70):
                continue
            seen_x.add(a)
            seen_y.add(b)
            accepted.append((row["en"], row["ru"]))
        return accepted
    base = take(N_TRAIN), take(N_DEV)
    if offset:
        take(offset)  # Keep the same exclusions while advancing to a later block.
    return (*base, take(extra)) if extra else base


def lexicon(tok):
    en, ru = [], []
    for i in range(VOCAB):
        text = tok.decode([i]).strip().casefold().replace("ё", "е")
        en.append(text if re.fullmatch("[a-z]{2,}", text) else None)
        ru.append(text if re.fullmatch("[а-я]{2,}", text) else None)
    return en, ru


def features(tok, records, column, labels):
    out = []
    for i in range(0, len(records), 512):
        seqs = tok.encode_batch([r[column] for r in records[i:i+512]], add_special_tokens=False)
        out.extend([[labels[t] for t in s.ids if t < VOCAB and labels[t] is not None] for s in seqs])
    return out


def evaluate(dx, dy, wx, wy):
    a, b = dx@wx, dy@wy
    aa, bb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (aa > 0) & (bb > 0)
    x = a[ok] / aa[ok, None]
    y = b[ok] / bb[ok, None]
    cos = (x*y).sum(axis=1)
    perm = np.random.default_rng(814).permutation(len(x))
    def rank(data):
        cov = data.T@data / len(data)
        return float(np.trace(cov)**2 / np.sum(cov**2))
    return dict(n=len(a), usable=int(ok.sum()), coverage=float(ok.mean()), cosine=float(cos.mean()),
                halves=[float(t.mean()) for t in np.array_split(cos, 2)],
                shuffled=float(np.mean((x*y[perm]).sum(axis=1))),
                effective_rank={"en": rank(x), "ru": rank(y)})


def passed(d, final):
    good = d["cosine"] >= .35 and abs(d["shuffled"]) <= .1 and d["coverage"] >= .8
    return bool(good and (not final or (min(d["effective_rank"].values()) >= 20 and min(d["halves"]) > 0)))


def train(args):
    t0, c0 = time.perf_counter(), time.process_time()
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Use the pinned Qwen3-0.6B tokenizer")
    if args.report.exists() or args.table.exists():
        raise FileExistsError("Use new output paths")
    tok = Tokenizer.from_file(str(args.tokenizer))
    raw = pairs(args.data, extra=10_000 if getattr(args, "whiten", False) else 0)
    train, dev = raw[:2]
    print("Pairs", len(train), len(dev), flush=True)
    words = lexicon(tok)
    mats, vocabs, eval_data = [], [], []
    train_data, fresh = [], []
    for side, labels in enumerate(words):
        tr = features(tok, train, side, labels)
        vox = vocabulary(tr)
        x, length, freq = matrix(tr, vox)
        mats.append((Ridge(x[::2], length[::2]), Ridge(x[1::2], length[1::2]), freq))
        vocabs.append(vox)
        val = features(tok, dev, side, labels)
        v, _, _ = matrix(val, vox)
        eval_data.append(v)
        if len(raw) > 2:
            train_data.append(x)
            extra = features(tok, raw[2], side, labels)
            fresh.append(matrix(extra, vox)[0])
        print("Features", side, len(vox), flush=True)
    xe, xo, fx = mats[0]
    ye, yo, fy = mats[1]
    out = dict(data_sha256=DATA, tokenizer_sha256=TOKENIZER, train=len(train), validation=len(dev),
               features=[len(v) for v in vocabs], seed_first=FIRST, runtime={})
    en, ru = [], []
    for idx in range(64):
        rng = np.random.default_rng(FIRST+idx)
        a0 = standardize(rng.choice([-1., 1.], size=xe.dim), fx)
        b0 = standardize(ye.fit(xe.project(a0)), fy)
        a1 = standardize(xo.fit(yo.project(b0)), fx)
        b1 = standardize(ye.fit(xe.project(a1)), fy)
        en.append(a1)
        ru.append(b1)
        if (idx+1)%8:
            continue
        print("Directions", idx+1, "wall", round(time.perf_counter()-t0, 3), flush=True)
        if idx+1 not in (8, 64):
            continue
        x, y = np.stack(en, axis=1), np.stack(ru, axis=1)
        stats = evaluate(*eval_data, x, y)
        stats["passed"] = passed(stats, idx+1 == 64)
        print(stats, flush=True)
        out[f"d{idx+1}"] = stats
        if idx+1 == 64 and len(raw) > 2:
            from research.prose_token.whiten import normalize
            x, y = normalize(x, y, *train_data, fx, fy)
            stats = evaluate(*fresh, x, y)
            stats["passed"] = passed(stats, True)
            print("Fresh", stats, flush=True)
            out["whiten"] = stats
        out["runtime"][str(idx+1)] = dict(wall_s=time.perf_counter()-t0, cpu_s=time.process_time()-c0)
        if idx+1 == 64 and stats["passed"]:
            mapping = np.full(VOCAB, -1, dtype=np.int32)
            for column, offset in enumerate((0, len(vocabs[0]))):
                for i, w in enumerate(words[column]):
                    if w in vocabs[column]:
                        mapping[i] = offset + vocabs[column][w]
            basis = (np.vstack([x, y])/np.sqrt(64)).astype(np.float32)
            np.savez_compressed(args.table, mapping=mapping, basis=basis, version="P2-1")
            out["table_sha256"] = digest(args.table)
            out["active_ids"] = int((mapping >= 0).sum())
        args.report.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
        if not stats["passed"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "table", "report"):
        p.add_argument("--"+name, type=Path, required=True)
    train(p.parse_args())
