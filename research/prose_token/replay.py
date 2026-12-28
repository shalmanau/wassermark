"""P2a. Matched repetition and boundary detector controls on pre-existing H2b."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import WORD, SEEDS, dense_ids, digest, markllm_unigram, source_lexicon
from wassermark.evaluation import empirical_threshold, paired_delta, rank_auc

MODES = ("raw", "counts", "root", "unique", "boundary")
METHODS = ("unigram", "h2")
VIEWS = ("en8", "en16", "en24", "en32", "de", "cut")
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def scores(seq, first, alt, lookup):
    """Output axes: 5 detector types, 3 frozen keys."""
    counts = Counter(seq)
    base = np.zeros(3) if not counts else sum((lookup[t]*k for t, k in counts.items()))
    length = max(1, len(seq))
    norm = max(1, sum(k*k for k in counts.values()))
    unique = max(1, len(counts))
    root = np.zeros(3) if not counts else sum((lookup[t]*np.sqrt(k) for t, k in counts.items()))
    individual = np.zeros(3) if not counts else sum((lookup[t] for t in counts))
    boundary = Counter(set(first))
    boundary.update(set(alt))
    mixed = np.zeros(3) if not boundary else sum((lookup[t]*k for t, k in boundary.items()))
    mixed_norm = max(1, sum(k*k for k in boundary.values()))
    return np.stack((base/np.sqrt(length), base/np.sqrt(norm), root/np.sqrt(length),
                     individual/np.sqrt(unique), mixed/np.sqrt(mixed_norm)))


def load(args):
    with (args.run/"transformed.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(s) for s in f]
    if len(rows) != 6048 or digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Require one complete H2b run and GPT2 tokenizer")
    meta = json.loads((args.run/"progress.json").read_text())
    if meta["smoke"] or digest(args.run/"tables.npz") != meta["fit"]["table_sha256"]:
        raise ValueError("Missing or different learned weights")
    rows = [r for r in rows if r["method"] == "clean" or r["method"] in METHODS]
    index = {x: [] for x in ("calibration", "negative", "clean")}
    for i, row in enumerate(rows):
        if len(row["ids"]) != 32:
            raise ValueError("Unexpected length")
        if row["group"] != "paired":
            index[row["group"]].append(i)
        elif row["method"] == "clean":
            index["clean"].append(i)
        else:
            index.setdefault((row["method"], row["key"]), []).append(i)
    for k, ids in index.items():
        expected = 1152 if k in ("calibration", "negative") else 288
        if len(ids) != expected or len({rows[i]["source"] for i in ids}) != expected:
            raise ValueError("Source count changed")
        if isinstance(k, tuple) and [rows[i]["source"] for i in ids] != [rows[i]["source"] for i in index["clean"]]:
            raise ValueError("Not paired")
    pools = [set(rows[i]["source"] for i in index[k]) for k in ("calibration", "negative", "clean")]
    if len(set.union(*pools)) != 2592:
        raise ValueError("Sources overlap")
    with np.load(args.run/"tables.npz", allow_pickle=False) as data:
        weights = dict(data)
    return rows, index, weights, meta


def evaluate(rows, index, measures, report, view, method):
    sources = [rows[i]["source"] for i in index["clean"]]
    result = {}
    totals = {}
    for mode_ix, mode in enumerate(MODES):
        shifts, detection = [], {}
        for j, key in enumerate(SEEDS):
            z = measures[:, mode_ix, j]
            cal, neg, clean, pos = (z[index[group]] for group in
                                    ("calibration", "negative", "clean", (method, key)))
            shifts.append((pos-clean)/cal.std(ddof=1))
            for alpha in (.01, .001):
                t = empirical_threshold(cal, alpha)
                tp, fp = pos > t, neg > t
                detection.setdefault(alpha, []).append((tp, fp, rank_auc(pos, neg)))
                if mode == "raw" and view in ("en32", "de", "cut"):
                    tag = "en" if view == "en32" else view
                    ref = next(x for x in report["points"] if x["method"] == method and
                               x["key"] == key and x["view"] == x["threshold_from"] == tag
                               and x["nominal_fpr"] == alpha)
                    if tp.sum() != ref["tpr"]["k"] or fp.sum() != ref["fpr"]["k"]:
                        raise ValueError("Published raw cell did not reproduce")
        d = np.mean(shifts, axis=0)
        row = dict(d=float(d.mean()))
        for alpha, terms in detection.items():
            pos, neg, auc = zip(*terms)
            tp, fp = np.array(pos), np.array(neg)
            totals[mode, alpha] = tp.mean(0)
            row[str(alpha)] = dict(tp_by_key=tp.sum(1).tolist(), fp_by_key=fp.sum(1).tolist(),
                                    tpr=float(tp.mean()), fpr=float(fp.mean()), auc=float(np.mean(auc)))
        result[mode] = row
    gain = paired_delta(totals["unique", .01], totals["raw", .01], sources, seed=815, draws=3000)
    result["unique_minus_raw"] = gain
    if view == "en32":
        result["passed"] = bool(gain["delta"] >= .05 and gain["lo"] > 0
                                and result["unique"]["0.01"]["fpr"] <= .015)
    return result


def text_forms(rows, tok, view):
    if view.startswith("en"):
        length = int(view[2:])
        hidden = [r["ids"][:length] for r in rows]
        texts = tok.decode_batch(hidden)
        if length == 32 and texts != [r["en"] for r in rows]:
            raise ValueError("Decode mismatch")
    else:
        hidden = None
        texts = [r[view] for r in rows]
    original = dense_ids(texts, tok)
    canonical = dense_ids([t.strip() for t in texts], tok)
    leading = dense_ids([" "+t.strip() for t in texts], tok)
    return texts, original, canonical, leading, hidden


def run(args):
    rows, index, data, meta = load(args)
    report = json.loads((args.run/"report.json").read_text())
    tok = Tokenizer.from_file(str(args.tokenizer))
    unigram = np.stack([markllm_unigram(tok.get_vocab_size(), k) for k in SEEDS], axis=-1)
    lex = source_lexicon(tok)
    zero = np.zeros(3)
    weights = {}
    for lang, tag in (("en", "a1"), ("de", "b1")):
        matrix = np.stack([data[f"{tag}_{k}"] for k in SEEDS], axis=-1)
        weights[lang] = dict(zip(data[lang], matrix, strict=True))
    out = dict(model=meta["model"], keys=list(SEEDS), n_positive=288, n_negative=1152,
               source_sha256=meta["source_sha256"], n_inputs=len(rows), views={})
    for view in VIEWS:
        texts, raw, canonical, leading, hidden = text_forms(rows, tok, view)
        stats = dict(blank=sum(not t.strip() for t in texts))
        if hidden:
            stats["changed"] = sum(a != b for a, b in zip(raw, hidden, strict=True))
        for method in METHODS:
            lookup = unigram if method == "unigram" else weights["de" if view == "de" else "en"]
            def encode(ids, text):
                if method == "unigram":
                    return ids
                items = WORD.findall(text.lower()) if view == "de" else [lex[i] for i in ids if lex[i] is not None]
                for t in items:
                    lookup.setdefault(t, zero)
                return items
            z, diff = [], []
            for i, text in enumerate(texts):
                sequence = encode(raw[i], text)
                point = scores(sequence, encode(canonical[i], text), encode(leading[i], text), lookup)
                z.append(point)
                if hidden:
                    ideal = encode(hidden[i], text)
                    truth = scores(ideal, ideal, ideal, lookup)
                    diff.append(np.abs(point-truth))
            summary = evaluate(rows, index, np.stack(z), report, view, method)
            if diff:
                summary["mean_abs_delta_from_hidden_ids"] = dict(zip(MODES, np.mean(diff, axis=(0, 2)).tolist()))
            stats[method] = summary
            print(view, method, "raw/unique tpr", *(round(summary[m]["0.01"]["tpr"], 3)
                                                   for m in ("raw", "unique")), flush=True)
        out["views"][view] = stats
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
