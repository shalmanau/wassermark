"""Private H2c translation, blind re-tokenization, cross-fitted operating points.

Only report.json is a public aggregate. Keep the rest of --out private.
Run after the 384-prompt pilot for both families and all four marked arms.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from research.diffusion.align import digest
from research.diffusion.controls import delete_words
from research.diffusion.qwen_marks import make_mark
from research.diffusion.qwen_pilot import save
from wassermark.evaluation import empirical_threshold, rank_auc
from wassermark.qwen3 import SOURCES

FAMILIES = ("ar", "mdlm")
METHODS = ("h2", "one_way", "unigram", "dmark_predict")
VIEWS = ("en", "de", "cut")
N, BLOCK = 384, 64


def crossfit(null, marked, calibration):
    """For 6 folds use only the 320 held-out clean scores to set each threshold."""
    if any(len(s) != N for s in (null, marked, calibration)):
        raise ValueError("This operating point requires the preregistered 384 prompts")
    tp, fp, thresholds = 0, 0, []
    for i in range(0, N, BLOCK):
        keep = np.ones(N, dtype=bool)
        keep[i:i+BLOCK] = False
        t = empirical_threshold(calibration[keep], .01)
        tp += int(np.count_nonzero(marked[~keep] > t))
        fp += int(np.count_nonzero(null[~keep] > t))
        thresholds.append(float(t))
    return dict(n=N, tp=tp, fp=fp, tpr=tp/N, fpr=fp/N, nominal=.01, strict_gt=thresholds,
                n_calibration=N-BLOCK, max_uniform_rank=3/321)


def effect(clean, marked, idx=None):
    if idx is not None:
        clean, marked = clean[idx], marked[idx]
    scale = clean.std(axis=-1, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("No variation in clean detector scores")
    return (marked-clean).mean(axis=-1)/scale


def joint_gate(pairs, seed=715, draws=3000):
    """Keep the same question, method, model and clean controls together."""
    if any(len(x) != N for observations in pairs.values() for x in observations):
        raise ValueError("Source counts differ from the preregistration")

    def worst(idx=None):
        gains = []
        for family in FAMILIES:
            h2 = effect(*pairs[family, "h2"], idx=idx)
            gains.extend(h2 - effect(*pairs[family, m], idx=idx) for m in METHODS[1:])
        return np.min(np.array(gains), axis=0)

    smallest = float(min(effect(*pairs[f, "h2"]) for f in FAMILIES))
    delta = float(worst())
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for i in range(0, draws, 100):
        sample = rng.integers(0, N, size=(min(100, draws-i), N))
        values[i:i+len(sample)] = worst(sample)
    lo, hi = np.quantile(values, [.025, .975])
    return dict(min_d=smallest, min_gain=delta, ci95_min_gain=[float(lo), float(hi)], seed=seed,
                draws=draws, n_sources=N, passed=bool(smallest >= .35 and delta >= .2 and lo > 0))


def read_all(root, meta, key):
    files, ids = {}, None
    for family in FAMILIES:
        for method in ("clean", *METHODS):
            label = f"{family}-{method}-{0 if method == 'clean' else key}-0"
            path = root / (label + ".jsonl")
            if digest(path) != meta["arms"][label]["sha256"]:
                raise ValueError(f"{label} changed or incomplete")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            current = [(r["source"], r["prompt"], r["answer"]) for r in rows]
            if len(current) != N or len({r[0] for r in current}) != N:
                raise ValueError("Need one answer for every pilot source")
            if ids is not None and current != ids:
                raise ValueError("Mismatch in ordering, questions or references")
            ids = current
            files[family, method] = (label, rows)
    return files


def blind_packet(out, files):
    rng = random.Random(715)
    selected = rng.sample(range(N), 24)
    packets = []
    for i in selected:
        for family in FAMILIES:
            for method in ("clean", "h2"):
                _, rows = files[family, method]
                row = rows[i]
                packets.append((family, method, {k: row[k] for k in ("source", "prompt", "answer", "completion")}))
    rng.shuffle(packets)
    blind, key = [], []
    for ix, (family, method, row) in enumerate(packets):
        blind.append(dict(item=ix, **row))
        key.append(dict(item=ix, family=family, method=method))
    save(out / "blind.json", blind)
    save(out / "review-key.json", key)


def prepare_views(files, out, models, device, batch):
    from wassermark.encoders import Translator
    from experiments.cards import fetch
    from research.diffusion.pilot import MT_SHA

    mt, stats = None, {}
    for label, rows in files.values():
        src = [r["completion"] for r in rows]
        path = out / (label+"-de.json")
        if path.exists():
            metrics = json.loads(path.read_text())
            if metrics["en"] != src:
                raise ValueError("Translated files do not match the saved answers")
        else:
            if mt is None:
                root = fetch("en-de", models)
                if digest(root / "pytorch_model.bin") != MT_SHA:
                    raise ValueError("Unexpected Marian weights")
                mt = Translator(root, device=device, half=False)
                mt.translate(["An example for warmup."], batch_size=1)
            t0 = time.perf_counter()
            texts = mt.translate(src, batch_size=batch)
            metrics = dict(en=src, de=texts, seconds=time.perf_counter()-t0, batch=batch, device=device)
            save(path, metrics)
        for r, text in zip(rows, metrics["de"], strict=True):
            r["en"] = r["completion"]
            r["de"] = text
            r["cut"] = delete_words(r["en"], int(r["source"].split("/")[-1]))
        stats[label] = {k: metrics[k] for k in ("seconds", "batch", "device")}
        stats[label]["empty"] = sum(not r["de"].strip() for r in rows)
    return stats


def quality_gate(meta, files, family):
    plain = meta["arms"][files[family, "clean"][0]]
    h2 = meta["arms"][files[family, "h2"][0]]
    kl_ok, throughput = {}, {}
    for method in METHODS:
        info = meta["arms"][files[family, method][0]]
        kl_ok[method] = bool(info["fit_kl"]["reached"] and abs(info["kl"]-.08) <= .016)
        throughput[method] = plain["computed_per_second"]/info["computed_per_second"] - 1
    answer_loss = (plain["answer_present"]-h2["answer_present"])/N
    repeat = h2["repeat3"] - plain["repeat3"]
    length_ratio = h2["visible_tokens"]/plain["visible_tokens"] if plain["visible_tokens"] else None
    quality = (h2["nonempty"]/N >= .9 and answer_loss <= .05 and repeat <= .02
               and length_ratio is not None and abs(length_ratio-1) <= .2)
    return dict(kl_ok=kl_ok, equal_budget=all(kl_ok.values()), answer_loss=answer_loss,
                repeat_delta=repeat, length_ratio=length_ratio, quality=quality, overhead=throughput)


def analyse(files, tok, tables, key, meta):
    scores, detailed, paired_de = {}, {}, {}
    for method in METHODS:
        t0 = time.perf_counter()
        mark = make_mark(method, key, tables, tok)
        prep = time.perf_counter()-t0
        for family in FAMILIES:
            plain = files[family, "clean"][1]
            marked = files[family, method][1]
            for view in VIEWS:
                before = time.perf_counter()
                values, zeros = mark.score([r[view] for r in plain+marked], "de" if view == "de" else "en")
                duration = time.perf_counter()-before
                if not np.all(np.isfinite(values)):
                    raise ValueError("Nonfinite score")
                null, positive = np.split(values, 2)
                scores[family, method, view] = (null, positive)
                row = dict(d=float(effect(null, positive)), auc=rank_auc(positive, null),
                           zero_features=zeros, n_scored=2*N, seconds=duration, setup_seconds=prep,
                           within_view=crossfit(null, positive, null))
                if view != "en":
                    row["from_en"] = crossfit(null, positive, scores[family, method, "en"][0])
                if view == "de":
                    paired_de[family, method] = (null, positive)
                detailed[f"{family}-{method}-{view}"] = row
        del mark
    gate = joint_gate(paired_de)
    quality = {f: quality_gate(meta, files, f) for f in FAMILIES}
    return dict(key=key, details=detailed, effect=gate, quality=quality,
                automatic_pass=gate["passed"] and all(q["quality"] and q["equal_budget"] for q in quality.values()))


def main(args):
    meta = json.loads((args.run / "progress.json").read_text())
    if meta["engineering"] or meta["n"] != N:
        raise ValueError("Only a complete Q1 pilot can be evaluated")
    if digest(args.tables) != meta["tables"]["table_sha256"]:
        raise ValueError("Use the generation tables for detection")
    with np.load(args.tables, allow_pickle=False) as data:
        tables = dict(data)
    if digest(args.tokenizer) != SOURCES["ar"][3]:
        raise ValueError("Expected the frozen Qwen3 AR tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    files = read_all(args.run, meta, args.key)
    args.out.mkdir(exist_ok=True, parents=True)
    blind_packet(args.out, files)
    transforms = prepare_views(files, args.out, args.models, args.device, args.batch)
    gc.collect()
    torch.cuda.empty_cache()
    result = analyse(files, tokenizer, tables, args.key, meta)
    result["translation"] = transforms
    result["generation"] = {label: {k: v for k, v in meta["arms"][label].items() if k != "batches"}
                            for label, _ in files.values()}
    save(args.out / "report.json", result)
    print("H2c", result["effect"], result["quality"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "out", "models", "tables", "tokenizer"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--key", type=int, default=17)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
