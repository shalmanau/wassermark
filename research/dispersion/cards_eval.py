"""H4.5: fixed candidate budget on paired DistilGPT2 and MDLM C1 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from research.dispersion.trend import Mark, detect, direction, encode
from research.dispersion.trend_eval import ALPHAS, edits
from wassermark.dispersion import analytic_pvalue, key_for, select
from wassermark.evaluation import paired_delta, rank_auc, rate

MODELS = ("distilgpt2", "mdlm")
SEEDS = (2027, 2039, 2053)
UNORDERED = ("dispersion", "semfield", "semfield_pl", "trait_pos")
METHODS = (
    "gaps", "inversions", "trend", "raw", "position", "h5", "h4_h1", "h1",
    "field_joint", *UNORDERED,
)


def load_outputs(root):
    sources = {}
    ids = None
    for model in MODELS:
        path = root / f"{model}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        current = [(r["id"], r["prompt_ids"]) for r in rows[::4]]
        expected = [(s, p, j) for s, p in current for j in range(4)]
        observed = [(r["id"], r["prompt_ids"], r["variant"]) for r in rows]
        if (
            len(rows) != 480 or len(set(s for s, _ in current)) != 120
            or any(len(p) != 16 for _, p in current)
            or any(len(r["completion_ids"]) != 32 for r in rows)
            or expected != observed
        ):
            raise ValueError(f"{model}: expected four 32-token outputs per 16-token source")
        if ids is not None and current != ids:
            raise ValueError("the two generators do not share the same sources and prefixes")
        ids = current
        sources[model] = rows
    return sources


def verify_generation(sources, c1):
    """Prevent accidentally joining another run or a different C1 budget."""
    meta = c1["metadata"]
    if (meta["examples"], meta["variants"]) != (120, 4):
        raise ValueError("H4.5 needs all 120 C1 prompts and all four continuations")
    for model, rows in sources.items():
        stats = c1["generators"][model]
        if stats["generated_tokens"] != len(rows) * 32:
            raise ValueError(f"{model}: mismatched generation budget")
        if sum(not r["completion"].strip() for r in rows) != stats["empty"]:
            raise ValueError(f"{model}: mismatched number of empty completions")


def text_quality(sources, models_dir, cache):
    """Prepare per-option quality proxies once. Score every candidate symmetrically."""
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from experiments.cards import AR_SHA, repeat3, sha
    from wassermark.encoders import MiniEncoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ar_path = models_dir / "distilgpt2"
    if sha(ar_path / "model.safetensors") != AR_SHA:
        raise ValueError("use the C1 DistilGPT2 checkpoint")
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["digest"]) != digest:
                raise ValueError("quality cache belongs to another C1 run")
            return {k: data[k] for k in data.files if k != "digest"}
    tok = Tokenizer.from_file(str(ar_path / "tokenizer.json"))
    prompts = [tok.decode(r["prompt_ids"]) for r in sources["distilgpt2"][::4]]
    enc = MiniEncoder(models_dir / "minilm", device="cpu")
    values = {"prompt": enc.encode(prompts, batch_size=24).reshape(10, 12, 384)}
    del enc
    lm = AutoModelForCausalLM.from_pretrained(
        ar_path, use_safetensors=True, local_files_only=True
    ).eval()
    with torch.inference_mode():
        for model, rows in sources.items():
            nll = []
            for start in range(0, len(rows), 12):
                batch = rows[start:start + 12]
                ids = torch.tensor([r["prompt_ids"] + r["completion_ids"] for r in batch])
                # The last prompt token predicts the first completion token.
                logits = lm(ids, use_cache=False).logits[:, 15:-1]
                ce = F.cross_entropy(logits.transpose(1, 2), ids[:, 16:], reduction="none")
                nll.extend(ce.mean(1).tolist())
            values[model + "_nll"] = np.asarray(nll).reshape(10, 12, 4)
            values[model + "_repeat3"] = np.array([
                repeat3(r["completion_ids"]) for r in rows
            ]).reshape(10, 12, 4)
            print(model, "quality computed", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, digest=digest, **values)
    return values


def key_for_method(seed, method):
    if method in UNORDERED:
        return key_for(seed, 384, 12, method)
    return direction(seed, 12, 384, method)


def choose(x, key, method):
    if method in UNORDERED:
        return Mark(select(x, key, method), np.arange(len(x)))
    return encode(x, key, method)


def check(y, key, method):
    if method not in UNORDERED:
        return detect(y, key, method)
    if method == "trait_pos":
        key = key[:len(y)]
    if method == "dispersion" and np.all(y == y[0]):
        return 1.0, False
    if method in ("semfield", "semfield_pl") and not np.any(y.sum(axis=0)):
        return 1.0, False
    return analytic_pvalue(y, key, method), True


def paired_quality(variants, metrics):
    report = {}
    for name, matrix in metrics.items():
        by_list = matrix[np.arange(10)[:, None], np.arange(12), variants].mean(axis=1)
        reference = matrix.mean(axis=(1, 2))
        report[name] = {
            "selected": float(by_list.mean()),
            "uniform_four": float(reference.mean()),
            "change": paired_delta(by_list, reference, np.arange(10)),
        }
    report["passed"] = (
        report["nll"]["change"]["delta"] <= 0.1
        and report["repeat3"]["change"]["delta"] <= 0.02
        and report["cosine_to_prompt"]["change"]["delta"] >= -0.03
    )
    return report


def views_for(views, i, mark, keep, shuffle):
    out = {}
    for lang, table in views.items():
        x = mark.apply(table[i])
        out[lang] = x
        out[lang + "_drop"] = x[keep[i, mark.order]]
    out["shuffle"] = out["en"][shuffle[i]]
    return out


def evaluate(views, seed, method, metrics):
    keep, shuffle = edits(10)
    key = key_for_method(seed, method)
    indices = []
    results = {}
    base = Mark(np.zeros(12, dtype=int), np.arange(12))
    for i, x in enumerate(views["en"]):
        mark = choose(x, key, method)
        if (
            not np.array_equal(np.sort(mark.order), np.arange(12))
            or not np.all((0 <= mark.variants) & (mark.variants < 4))
        ):
            raise AssertionError("all twelve original source IDs must be preserved once")
        indices.append(mark.variants)
        marked = views_for(views, i, mark, keep, shuffle)
        clean = views_for(views, i, base, keep, shuffle)
        for condition, y in marked.items():
            row = results.setdefault(condition, {"pos": [], "neg": [], "abstain": [0, 0]})
            for col, doc in enumerate((y, clean[condition])):
                p, valid = check(doc, key, method)
                row[("pos", "neg")[col]].append(p)
                row["abstain"][col] += int(not valid)
    by_condition = {}
    for condition, group in results.items():
        p, q = np.array(group["pos"]), np.array(group["neg"])
        by_condition[condition] = {
            "auroc": rank_auc(-p, -q),
            "abstain_positive": group["abstain"][0],
            "abstain_negative": group["abstain"][1],
            **{
                str(alpha): {"tp": int((p <= alpha).sum()), "fp": int((q <= alpha).sum())}
                for alpha in ALPHAS
            },
        }
    indices = np.stack(indices)
    return {
        "n": 10,
        "seed": seed,
        "method": method,
        "changed_from_first_variant": float(np.mean(indices != 0)),
        "conditions": by_condition,
        "quality": paired_quality(indices, metrics) if seed == SEEDS[0] else None,
    }


def profile(pool, method):
    key = key_for_method(SEEDS[0], method)
    rows = []
    for x in list(pool[:5]) + list(pool):
        start = perf_counter_ns()
        marked = choose(x, key, method)
        elapsed = perf_counter_ns() - start
        y = marked.apply(x)
        start = perf_counter_ns()
        check(y, key, method)
        rows.append((elapsed, perf_counter_ns() - start))
    timing = np.asarray(rows[5:]) / 1e6
    return {
        k: {"median_ms": float(np.median(v)), "q95_ms": float(np.quantile(v, 0.95))}
        for k, v in zip(("selection", "detection"), timing.T, strict=True)
    }


def load_views(path):
    with np.load(path, allow_pickle=False) as data:
        views = {k: data[k] for k in data.files}
    if not {"en", "de"}.issubset(views) or any(
        x.shape != (10, 12, 4, 384) or not np.allclose(np.linalg.norm(x, axis=3), 1.0, atol=1e-5)
        for x in views.values()
    ):
        raise ValueError("expected complete and aligned C1 views")
    return views


def study(root, models_dir, cache):
    sources = load_outputs(root)
    c1 = json.loads((root / "cards.json").read_text())
    verify_generation(sources, c1)
    features = text_quality(sources, models_dir, cache)
    output = {
        "ids_sha256": hashlib.sha256(
            json.dumps([r["id"] for r in sources["mdlm"][::4]]).encode()
        ).hexdigest(),
        "device": c1["metadata"]["device"],
        "n_unique_source_lists": 10,
        "distinct_16_token_prefixes": len({tuple(r["prompt_ids"]) for r in sources["mdlm"]}),
        "exact_intervals_by_count": [rate(i, 10) for i in range(11)],
        "models": {},
    }
    for model in MODELS:
        continuation = load_views(root / f"{model}-completion.npz")
        metrics = {
            "cosine_to_prompt": np.einsum("nlkd,nld->nlk", continuation["en"], features["prompt"]),
            "nll": features[model + "_nll"],
            "repeat3": features[model + "_repeat3"],
            "empty": np.array([
                not r["completion"].strip() for r in sources[model]
            ]).reshape(10, 12, 4),
        }
        report = {
            "views": {}, "generation": c1["generators"][model],
            "distinct_completion_strings": len({r["completion"] for r in sources[model]}),
        }
        for tag in ("completion", "text"):
            print(model, tag, flush=True)
            data = continuation if tag == "completion" else load_views(root / f"{model}-text.npz")
            rows = [
                evaluate(data, seed, method, metrics)
                for seed in SEEDS for method in METHODS
            ]
            report["views"][tag] = {
                "inputs_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()},
                "encoding_seconds": c1["embedding"][f"{model}-{tag}"],
                "by_seed": rows,
            }
            if tag == "completion":
                primary = {row["method"]: row for row in rows if row["seed"] == SEEDS[0]}
                r = primary["gaps"]["conditions"]
                report["timing"] = {m: profile(data["en"], m) for m in METHODS}
                report["gate_gaps"] = bool(
                    r["en"]["0.01"]["tp"] >= 9
                    and r["de_drop"]["0.01"]["tp"] >= 6
                    and r["shuffle"]["0.01"]["tp"] <= 2
                    and primary["gaps"]["quality"]["passed"]
                )
                report["gate_unordered"] = primary["dispersion"]["conditions"]["de"]["0.01"]["tp"] >= 6
        output["models"][model] = report
    for name in ("gate_gaps", "gate_unordered"):
        output[name] = all(row[name] for row in output["models"].values())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--quality-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = study(args.root, args.models, args.quality_cache)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("gate_gaps", report["gate_gaps"], "gate_unordered", report["gate_unordered"])
