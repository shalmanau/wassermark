"""Private H2b runner. Writes partial, local artefacts at every expensive stage.

Run as python -m research.diffusion.pilot with PYTHONPATH=src from the
repository root, or build the pinned notebook using pilot.json.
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
from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM

from experiments.cards import fetch, sync, repeat3, sha
from scripts.prepare_card_prompts import sample as c1_sample
from wassermark.diffusion import MDLM, GPT2_REVISION, sample_mdlm, sample_ar
from wassermark.encoders import Translator, batches
from wassermark.evaluation import assert_disjoint_sources
from research.diffusion.align import OPUS_SHA256, SEEDS, canonical, fit, train_dev
from research.diffusion.controls import Mark, Trace, METHODS, calibrate, delete_words

MARK_BASE = "https://raw.githubusercontent.com/THU-BPM/MarkLLM/55218a9f9783ad71b64d0c6a0006201b1fcf9d7d/dataset"
OPUS = "https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/805090dc28bf78897da9641cdf08b61287580df9/de-en"
GPT2 = f"https://huggingface.co/openai-community/gpt2/resolve/{GPT2_REVISION}"
DATA = {
    "processed_c4.json": (f"{MARK_BASE}/c4/processed_c4.json", "f3b99c010c5ea56709fd4f6984e84ba9aa08f6203c7816e2d029f2bef2fd45fc"),
    "validation.jsonl": (f"{MARK_BASE}/wmt16_de_en/validation.jsonl", "82cfe63ba06113abb464c48f137a8a996bfbff01e16b220ca1f3f303217aecc2"),
    "opus100-de-en.parquet": (f"{OPUS}/train-00000-of-00001.parquet", OPUS_SHA256),
}
TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
MT_SHA = "da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd"


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def download(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha(path) == expected:
        return path
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 75)) as resp:
                if not resp.ok:
                    raise ValueError(f"status {resp.status_code}")
                with tmp.open("wb") as f:
                    for part in resp.iter_content(2**20):
                        f.write(part)
            if sha(tmp) != expected:
                raise ValueError("unexpected file digest")
            tmp.replace(path)
            return path
        except (requests.RequestException, OSError, ValueError) as err:
            print("asset", path.name, "attempt", attempt + 1, type(err).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f"Could not verify {path.name}") from None
            time.sleep(2**attempt)


def external_gpt2(root):
    path = root / "gpt2"
    for name, sig in {
        "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
        "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    }.items():
        download(path / name, f"{GPT2}/{name}", sig)
    return path


def sources(c4, tok, args):
    """Deduplicate by ID, 16-token prompt and normalized reference continuation."""
    c1 = c1_sample(c4)
    reserved_ids = {int(r["id"].split(":")[-1]) for r in c1}
    prefixes = {tuple(tok.encode(r["prompt"]).ids[:16]) for r in c1}
    rows = [json.loads(s) for s in c4.read_text().splitlines()]
    refs = {canonical(rows[i]["natural_text"][:150]) for i in reserved_ids}
    candidates = []
    for i, row in enumerate(rows):
        text = row["prompt"].strip()
        if i in reserved_ids or "@" in text or "http" in text.lower():
            continue
        ids = tuple(tok.encode(text).ids[:16])
        ref = canonical(row["natural_text"][:150])
        if len(ids) != 16 or ids in prefixes or not ref or ref in refs:
            continue
        prefixes.add(ids)
        refs.add(ref)
        candidates.append(dict(source=i, prompt_ids=list(ids)))
    random.Random(211921).shuffle(candidates)
    out = {}
    counts = dict(tune=48, calibration=1152, negative=1152, paired=288)
    if args.smoke:
        # Draw exclusively from the development portion, never the main set.
        counts = dict(tune=2, calibration=2, negative=2, paired=2)
    if sum(counts.values()) > len(candidates):
        raise ValueError("Insufficient independent source prefixes")
    start = 0
    for name, count in counts.items():
        out[name] = candidates[start : start + count]
        start += count
    assert_disjoint_sources(c1=reserved_ids, **{k: [r["source"] for r in v] for k, v in out.items()})
    return out


def prepare(args, meta):
    t0 = time.perf_counter()
    distil = fetch("distilgpt2", args.models)
    if sha(distil / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Expected GPT-2 tokenizer")
    tok = Tokenizer.from_file(str(distil / "tokenizer.json"))
    raw = {name: download(args.cache / name, url, sig) for name, (url, sig) in DATA.items()}
    wmt = [json.loads(line) for line in raw["validation.jsonl"].read_text().splitlines()]
    split = sources(raw["processed_c4.json"], tok, args)
    save(args.out / "sources.json", split)
    meta["source_sha256"] = sha(args.out / "sources.json")
    meta["prepare_seconds"] = time.perf_counter() - t0
    table_path = args.out / "tables.npz"
    t0 = time.perf_counter()
    if args.tables is None:
        train, _ = train_dev(raw["opus100-de-en.parquet"], wmt)
        if len(train) != 66021:
            raise ValueError("OPUS training subset changed")
        meta["fit"] = fit(train, tok, table_path)
    else:
        table_path = args.tables
        meta["fit"] = dict(table_sha256=sha(table_path), reused=True)
    meta["fit_seconds"] = time.perf_counter() - t0
    with np.load(table_path, allow_pickle=False) as f:
        tables = dict(f)
    save(args.out / "progress.json", meta)
    return tok, tables, split


def hf_lm(path, device):
    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
    ).to(device).eval()


def peak(device):
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else None


def reset_peak(device):
    sync(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


@torch.inference_mode()
def generate(args, meta, tok, tables, split, store=None):
    t0 = time.perf_counter()
    path = fetch(args.model, args.models)
    if args.model == "mdlm":
        net = MDLM.load(path, device=args.device)
        sampler = sample_mdlm
        options = dict(steps=args.tokens // 2, boundaries=True)
    else:
        net = hf_lm(path, args.device)
        sampler = sample_ar
        options = {}
    options.update(n_tokens=args.tokens, top_k=64, temperature=1.0)
    meta["options"] = options
    inputs = {k: torch.tensor([r["prompt_ids"] for r in v], device=args.device) for k, v in split.items()}
    sync(args.device)
    meta["generator_load_seconds"] = time.perf_counter() - t0

    def draw(group, seed, label, bias=None, observe=None, warm=False):
        x = inputs[group][:args.batch] if warm else inputs[group]
        results, durations, peaks = [], [], []
        reset_peak(args.device)
        t0 = time.perf_counter()
        for i in range(0, len(x), args.batch):
            def sample(trace, i=i):
                return sampler(net, x[i:i+args.batch], seed=seed+i, bias=bias, observe=trace, **options)

            if store:
                result, duration, high = store.draw(label, i, x[i:i+args.batch], seed+i,
                                                   args.device, observe, sample)
                results.append(result)
                durations.append(duration)
                peaks.append(high)
            else:
                tb = time.perf_counter()
                results.append(sample(observe))
                sync(args.device)
                durations.append(time.perf_counter()-tb)
        seconds = sum(durations) if store else time.perf_counter() - t0
        high = max(peaks) if peaks and args.device.startswith("cuda") else peak(args.device)
        stats = dict(seconds=seconds, batch_seconds=durations, peak_mib=high,
                     tokens_per_second=len(x) * args.tokens / seconds)
        ids = torch.cat([r.ids for r in results]).cpu().tolist()
        kl = torch.cat([r.kl for r in results]).mean(-1).cpu().tolist()
        nll = torch.cat([r.base_nll for r in results]).mean(-1).cpu().tolist()
        if max(max(seq) for seq in ids) >= 50256 or any(len(seq) != args.tokens for seq in ids):
            raise ValueError("Non-lexical special token or incomplete generation")
        return list(zip(ids, kl, nll, strict=True)), stats

    rows = []
    meta["arms"] = {}
    _, meta["warmup"] = draw("tune", 119, "warmup-clean", warm=True)
    trace = Trace()
    _, meta["trace"] = draw("tune", 773, "trace", observe=trace)
    print("Clean trace ready", meta["trace"]["seconds"], flush=True)
    output = args.out / "generated.jsonl"
    staging = output.with_suffix(".jsonl.partial") if store else output
    if store:
        staging.write_text("")

    def complete(group, seed, method="clean", key=0, bias=None, info=None):
        label = f"{group}-{method}-{key}"
        data, stats = draw(group, seed, label, bias=bias)
        local = []
        for source, (ids, kl, nll) in zip(split[group], data, strict=True):
            text = tok.decode(ids)
            local.append(dict(
                **source, group=group, method=method, key=key, ids=ids, en=text,
                kl=kl, base_nll=nll, repeat3=repeat3(ids), retokenized_changed=tok.encode(text).ids != ids,
            ))
        with staging.open("a") as f:
            for r in local:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        rows.extend(local)
        stats.update(info or {})
        stats.update(n=len(data), actual_kl=float(np.mean([r["kl"] for r in local])))
        meta["arms"][label] = stats
        save(args.out / "progress.json", meta)
        print(label, len(data), "seconds", round(stats["seconds"], 2), "KL", round(stats["actual_kl"], 5), flush=True)

    complete("calibration", 89987)
    complete("negative", 57861)
    complete("paired", 45591)
    for key in args.keys:
        order = list(METHODS)
        random.Random(4242+key).shuffle(order)
        for method in order:
            t0 = time.perf_counter()
            mark = Mark(method, key, tables, tok, args.device)
            sync(args.device)
            info = {"init_seconds": time.perf_counter()-t0}
            info["fit_kl"] = calibrate(trace, mark)
            bias = mark.bias(info["fit_kl"]["delta"])
            _, info["warmup"] = draw("tune", 119, f"warmup-{method}-{key}", bias=bias, warm=True)
            complete("paired", 45591, method=method, key=key, bias=bias, info=info)
            del mark, bias
    if store:
        staging.replace(output)
    return rows


@torch.inference_mode()
def measure_quality(args, meta, rows, store=None):
    t0 = time.perf_counter()
    name = "distilgpt2" if args.model == "mdlm" else "gpt2"
    path = args.models / name if name == "distilgpt2" else external_gpt2(args.models)
    net = hf_lm(path, args.device)
    reset_peak(args.device)
    t1 = time.perf_counter()
    def evaluate(sequences):
        ids = torch.tensor(sequences, device=args.device)
        logits = net(input_ids=ids, use_cache=False).logits[:, 15:-1, :]
        labels = ids[:, 16:]
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return {"nll": loss.mean(-1).cpu().numpy()}

    for i in range(0, len(rows), args.batch):
        group = rows[i:i+args.batch]
        sequences = [r["prompt_ids"] + r["ids"] for r in group]
        result = (store.take("quality", f"{i:05d}", sequences, lambda: evaluate(sequences))
                  if store else evaluate(sequences))
        for r, nll in zip(group, result["nll"].tolist(), strict=True):
            r["external_nll"] = nll
    seconds = store.elapsed["quality"] if store else time.perf_counter()-t1
    meta["quality"] = dict(model=name, seconds=seconds, load_seconds=t1-t0, peak_mib=peak(args.device))
    save(args.out / "quality.json", [r["external_nll"] for r in rows])
    save(args.out / "progress.json", meta)
    print("External quality", meta["quality"], flush=True)


def translate(args, meta, rows, store=None):
    t0 = time.perf_counter()
    path = fetch("en-de", args.models)
    if sha(path / "pytorch_model.bin") != MT_SHA:
        raise ValueError("Unexpected Marian weights")
    mt = Translator(path, device=args.device, half=False)
    mt.translate(["An example for model warmup."], batch_size=1)
    reset_peak(args.device)
    t1 = time.perf_counter()
    output = args.out / "transformed.jsonl"
    staging = output.with_suffix(".jsonl.partial") if store else output
    with staging.open("w") as f:
        for i in range(0, len(rows), args.batch * 12):
            group = rows[i:i+args.batch*12]
            source = [r["en"] for r in group]
            if store:
                texts = [""] * len(source)
                for j, (idx, batch) in enumerate(batches(source, args.batch)):
                    def encode(batch=batch):
                        return {"de": np.asarray(mt.translate(batch, batch_size=args.batch))}
                    cached = store.take("translation", f"{i:05d}-{j:02d}", batch, encode)
                    for ix, text in zip(idx, cached["de"].tolist(), strict=True):
                        texts[ix] = text
            else:
                texts = mt.translate(source, batch_size=args.batch)
            for r, translated in zip(group, texts, strict=True):
                r["de"] = translated
                r["cut"] = delete_words(r["en"], r["source"])
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print("Translated", i + len(group), "/", len(rows), flush=True)
    sync(args.device)
    if store:
        staging.replace(output)
    seconds = store.elapsed["translation"] if store else time.perf_counter()-t1
    meta["translation"] = dict(seconds=seconds, load_and_warmup_seconds=t1-t0,
                               peak_mib=peak(args.device), empty=sum(not r["de"].strip() for r in rows))
    save(args.out / "progress.json", meta)


def main(args):
    t0 = time.perf_counter()
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "generated.jsonl").exists() and not (
        args.checkpoint and (args.out / "checkpoints/manifest.json").is_file()
    ):
        raise FileExistsError("Use a new --out directory to preserve previous runs")
    args.keys = SEEDS[:1] if args.smoke else SEEDS
    args.tokens = 4 if args.smoke else 32
    meta = dict(
        model=args.model, seed_keys=args.keys, smoke=args.smoke, batch=args.batch, device=args.device,
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        packages={name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "pyarrow", "scipy")},
        gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
    )
    store = None
    if args.checkpoint:
        from research.diffusion.checkpoints import Checkpoints
        store = Checkpoints.open(args, meta, __file__)
    save(args.out / "progress.json", meta)
    print(meta, flush=True)
    tok, tables, split = prepare(args, meta)
    print("Training and data ready", meta["fit"], flush=True)
    if store:
        store.check("inputs", dict(sources=meta["source_sha256"], tables=meta["fit"]["table_sha256"]))
    rows = generate(args, meta, tok, tables, split, store)
    gc.collect()
    torch.cuda.empty_cache()
    measure_quality(args, meta, rows, store)
    gc.collect()
    torch.cuda.empty_cache()
    translate(args, meta, rows, store)
    gc.collect()
    torch.cuda.empty_cache()
    meta["pre_report_seconds"] = time.perf_counter()-t0
    if store:
        meta["checkpoint"] = dict(loaded=store.hits, written=store.misses, batch_seconds=store.elapsed)
    save(args.out / "progress.json", meta)
    from research.diffusion.report import analyse
    analyse(args.out, tok, tables, rows, meta)
    print("Finished in", round(time.perf_counter()-t0, 3), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--models", type=Path, default=Path("/kaggle/temp/wassermark/models"))
    p.add_argument("--cache", type=Path, default=Path("/kaggle/temp/wassermark/data"))
    p.add_argument("--tables", type=Path, help="Reuse a previously fitted table, e.g. for smoke tests")
    p.add_argument("--device", default="cpu")
    p.add_argument("--model", default="mdlm", choices=["mdlm", "distilgpt2"])
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--checkpoint", action="store_true", help="Save and reuse local batch outputs atomically")
    p.add_argument("--smoke", action="store_true", help="Debug only on a subset of the tuning prompts")
    main(p.parse_args())
