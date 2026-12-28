"""Private paired Qwen3/SciQ pilot. See qwen_engineering.md and qwen_pilot.md.

Examples, from repository root with PYTHONPATH=src:
  python -m research.diffusion.qwen_pilot --engineering --family both --arms clean ...
  python -m research.diffusion.qwen_pilot --family both --arms clean,h2,one_way,unigram,dmark_bidir ...
Only the clean arm is enabled by default. It requires no H2 tables or OPUS.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import requests
import torch

from research.qwen.prepare import SYSTEM, normalize
from wassermark.qwen3 import ORDINARY, Qwen3, SOURCES, _digest, chat_text

CONFIG = {
    "mdlm": "02494589af3c9284b381929c576e5865c8f026b5bfed4b9a08d1b38bd4b8623e",
    "ar": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
}
GENERATOR = dict(max_new_tokens=48, temperature=0.8, top_k=64, stop_at_eos=True)
DIFFUSION = dict(block_size=16, steps=24)
BASE_SEED = 41017
METHODS = ("clean", "h2", "one_way", "unigram", "dmark_bidir", "dmark_predict")


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fetch(path, url, expected):
    """Fetch one public file. Never load a remote Python module or print signed URLs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and _digest(path) == expected:
        return path
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for part in response.iter_content(2**20):
                        stream.write(part)
            if _digest(tmp) != expected:
                raise ValueError("Unexpected digest")
            tmp.replace(path)
            return path
        except (OSError, requests.RequestException, ValueError) as err:
            print("Download", path.name, attempt + 1, type(err).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f"Could not verify {path.name}") from None
            time.sleep(2**attempt)


def checkpoint(root, family):
    name, commit, weights_sha, tokenizer_sha = SOURCES[family]
    out = root / name.split("/")[-1]
    for filename, digest in (("config.json", CONFIG[family]),
                             ("tokenizer.json", tokenizer_sha), ("model.safetensors", weights_sha)):
        fetch(out / filename, f"https://huggingface.co/{name}/resolve/{commit}/{filename}", digest)
    return out


def read_inputs(args):
    manifest = json.loads((Path(__file__).parent.parent / "qwen/sources.json").read_text())["files"]

    def read(path, tag):
        if not path:
            return []
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if _digest(path) != manifest[tag]["sha256"] or len(rows) != manifest[tag]["rows"]:
            raise ValueError(f"{tag} does not match the preregistered SciQ sample")
        return rows

    tune, pilot = read(args.tune, "tune"), read(args.data, "pilot")
    all_rows = tune + pilot
    if len({r["source"] for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated source")
    if len({normalize(r["prompt"]) for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated normalized question")
    if args.engineering:
        if not tune or args.arms != ["clean"] or args.variants != 1:
            raise ValueError("Use --tune, --arms clean and --variants 1 for the engineering check")
        return tune, tune[:24]
    if not pilot or (any(m != "clean" for m in args.arms) and not tune):
        raise ValueError("Provide --data pilot.jsonl and, for marked runs, --tune tune.jsonl")
    return tune, pilot


def repeat3(ids):
    triples = [tuple(ids[i:i+3]) for i in range(len(ids) - 2)]
    return 1 - len(set(triples)) / len(triples) if triples else 0.


def contains_reference(answer, text):
    ref = normalize(answer)
    return bool(ref) and f" {ref} " in f" {normalize(text)} "


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def settings(family):
    return {**GENERATOR, **(DIFFUSION if family == "mdlm" else {})}


@torch.inference_mode()
def draw(net, rows, seed, bias=None, trace=None):
    """No answer or metadata enters the prompt. Timing includes decoding to a string."""
    sync(net.device)
    start = time.perf_counter()
    strings = [chat_text(r["prompt"], SYSTEM) for r in rows]
    prompts = [e.ids for e in net.tokenizer.encode_batch(strings, add_special_tokens=False)]
    encoded = time.perf_counter()
    result = net.sample(prompts, seed=seed, bias=bias, observe=trace,
                        observe_predictions=trace.preview if trace is not None else None,
                        predict_neighbors=getattr(bias, "predict_neighbors", False),
                        **settings(net.family))
    sync(net.device)
    sampled = time.perf_counter()
    lengths = result.lengths.tolist()
    visible = [seq[:k] for seq, k in zip(result.ids.tolist(), lengths, strict=True)]
    texts = net.tokenizer.decode_batch(visible, skip_special_tokens=False)
    kl, nll = result.kl.cpu().numpy(), result.base_nll.cpu().numpy()
    elapsed = time.perf_counter() - start
    if trace is not None:
        trace.finish(result.lengths)
    out = []
    for i, (row, ids, text) in enumerate(zip(rows, visible, texts, strict=True)):
        if any(t < 0 or t >= ORDINARY for t in ids):
            raise ValueError("Generated a special token before the first stop")
        n = len(ids)
        # Through first stop inclusive. Also report all computed slots, including discarded tails.
        m = min(n + 1, GENERATOR["max_new_tokens"])
        if m > result.computed:
            raise ValueError("Continuation ended without a stop or reaching the length limit")
        out.append(dict(
            source=row["source"], prompt=row["prompt"], answer=row["answer"], completion=text,
            n_tokens=n, seconds=elapsed/len(rows), ids=ids, seed=seed, calls=result.steps,
            computed=result.computed, through_stop=m, hit_limit=n == GENERATOR["max_new_tokens"],
            kl=float(np.mean(kl[i, :m], dtype=np.float64)),
            all_kl=float(np.mean(kl[i, :result.computed], dtype=np.float64)),
            base_nll=float(np.mean(nll[i, :n], dtype=np.float64)) if n else None,
            repeat3=repeat3(ids), answer_present=contains_reference(row["answer"], text),
        ))
    stats = dict(seed=seed, n=len(rows), seconds=elapsed, tokenize_seconds=encoded-start,
                 sample_seconds=sampled-encoded, calls=result.steps,
                 computed=result.computed*len(rows), visible=sum(lengths))
    return out, stats


def summarize(rows, batches):
    seconds = sum(b["seconds"] for b in batches)
    visible = sum(r["n_tokens"] for r in rows)
    computed = sum(r["computed"] for r in rows)
    total = sum(r["through_stop"] for r in rows)
    nonempty = sum(bool(normalize(r["completion"])) for r in rows)
    ended = sum(not r["hit_limit"] for r in rows)
    repeat = float(np.mean([r["repeat3"] for r in rows]))
    return dict(
        n=len(rows), nonempty=nonempty, ended=ended,
        answer_present=sum(r["answer_present"] for r in rows), repeat3=repeat,
        seconds=seconds, visible_tokens=visible, computed_tokens=computed,
        tokens_per_second=visible/seconds, computed_per_second=computed/seconds,
        kl=sum(r["kl"]*r["through_stop"] for r in rows)/total,
        all_kl=sum(r["all_kl"]*r["computed"] for r in rows)/computed,
        base_nll=(sum((r["base_nll"] or 0.)*r["n_tokens"] for r in rows)/visible if visible else None),
        batches=batches,
    )


def arm(args, net, rows, method, key, variant, bias, info):
    label = f"{net.family}-{method}-{key}-{variant}"
    path = args.out / f"{label}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    if net.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(net.device)
    all_rows, batches = [], []
    with path.open("x") as stream:
        for i in range(0, len(rows), args.batch):
            seed = BASE_SEED + 100_000 * variant + i
            records, stats = draw(net, rows[i:i+args.batch], seed, bias=bias)
            for record in records:
                record.update(family=net.family, method=method, key=key, variant=variant)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            all_rows.extend(records)
            batches.append(stats)
            if len(batches) % 8 == 0:
                print(label, len(all_rows), "/", len(rows), flush=True)
    if [r["source"] for r in all_rows] != [r["source"] for r in rows]:
        raise ValueError("Order or coverage changed")
    result = summarize(all_rows, batches)
    result["peak_mib"] = (torch.cuda.max_memory_allocated(net.device) / 2**20
                          if net.device.type == "cuda" else None)
    if args.engineering:
        result["engineering_gate"] = (result["nonempty"] >= 22 and result["ended"] >= 18
                                      and result["repeat3"] <= 0.1)
    result.update(info)
    result["sha256"] = _digest(path)
    print(label, {k: v for k, v in result.items() if k != "batches"}, flush=True)
    return label, result


def family_run(args, meta, family, tune, rows, tables):
    start = time.perf_counter()
    path = checkpoint(args.models, family)
    loaded = time.perf_counter()
    net = Qwen3.load(path, device=args.device)
    sync(net.device)
    if net.family != family:
        raise ValueError("Wrong checkpoint")
    load_seconds = time.perf_counter()-loaded
    _, warm = draw(net, (tune or rows)[:args.batch], 119)
    meta["models"][family] = dict(repo=SOURCES[family][0], commit=SOURCES[family][1],
                                  dtype=str(net.model.dtype), options=settings(family),
                                  fetch_seconds=loaded-start, load_seconds=load_seconds,
                                  warmup=warm)
    if "clean" in args.arms:
        for variant in range(args.variants):
            label, stats = arm(args, net, rows, "clean", 0, variant, None, {})
            meta["arms"][label] = stats
            save(args.out / "progress.json", meta)
    marks = [method for method in args.arms if method != "clean"]
    if not marks:
        return
    from research.diffusion.qwen_marks import Trace, make_mark
    trace = Trace()
    trace_stats = []
    for i in range(0, len(tune), args.batch):
        _, stats = draw(net, tune[i:i+args.batch], 90113+i, trace=trace)
        trace_stats.append(stats)
    meta["models"][family]["calibration"] = trace_stats
    before = time.perf_counter()
    trace.save(args.out / f"{family}-trace.npz")
    meta["models"][family]["trace_save_seconds"] = time.perf_counter()-before
    for key in args.keys:
        order = list(marks)
        random.Random(4242+key).shuffle(order)
        for method in order:
            t0 = time.perf_counter()
            mark = make_mark(method, key, tables, net.tokenizer, args.device)
            sync(net.device)
            info = {"init_seconds": time.perf_counter()-t0}
            before = time.perf_counter()
            info["fit_kl"] = trace.calibrate(mark)
            bias = mark.bias(info["fit_kl"]["delta"])
            sync(net.device)
            info["fit_seconds_total"] = time.perf_counter()-before
            _, info["warmup"] = draw(net, tune[:args.batch], 119, bias=bias)
            label, stats = arm(args, net, rows, method, key, 0, bias, info)
            meta["arms"][label] = stats
            save(args.out / "progress.json", meta)
            del mark, bias


def main(args):
    start = time.perf_counter()
    if args.batch != 8 or args.variants < 1:
        raise ValueError("This protocol uses --batch 8 and --variants >= 1")
    if not args.arms or not set(args.arms) <= set(METHODS) or len(set(args.arms)) != len(args.arms):
        raise ValueError(f"Choose distinct arms from {METHODS}")
    if not args.keys or not set(args.keys) <= {17, 43, 101} or len(set(args.keys)) != len(args.keys):
        raise ValueError("Use unique keys from 17,43,101")
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "progress.json").exists():
        raise FileExistsError("Use a new --out directory")
    tune, rows = read_inputs(args)
    families = ("ar", "mdlm") if args.family == "both" else (args.family,)
    meta = dict(
        engineering=args.engineering, n=len(rows), system=SYSTEM,
        seed=BASE_SEED, batch=args.batch, device=args.device,
        gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        packages={n: importlib.metadata.version(n) for n in ("transformers", "tokenizers", "safetensors")},
        inputs={p.name: _digest(p) for p in (args.data, args.tune) if p},
        models={}, arms={},
    )
    save(args.out / "progress.json", meta)
    tables = {}
    if set(args.arms).intersection(("h2", "one_way")):
        from research.diffusion.qwen_marks import load_tables
        tables, meta["tables"] = load_tables(args, fetch)
    for family in families:
        family_run(args, meta, family, tune, rows, tables)
        gc.collect()
        torch.cuda.empty_cache()
    meta["total_seconds"] = time.perf_counter() - start
    save(args.out / "progress.json", meta)
    print("Finished", round(meta["total_seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--tune", type=Path)
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/qpilot"))
    p.add_argument("--models", type=Path, default=Path("/kaggle/temp/models"))
    p.add_argument("--cache", type=Path, default=Path("/kaggle/temp/data"))
    p.add_argument("--tables", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--family", choices=["ar", "mdlm", "both"], default="both")
    p.add_argument("--arms", type=lambda s: s.split(","), default=["clean"])
    p.add_argument("--keys", type=lambda s: [int(k) for k in s.split(",")], default=[17])
    p.add_argument("--variants", type=int, default=1, help="Number of clean candidates per question")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--engineering", action="store_true", help="Only the first 24 tuning prompts, clean")
    main(p.parse_args())
