"""C1. Matched real AR/MDLM continuations and the effect of translation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from wassermark.diffusion import MDLM, MDLM_REPO, MDLM_REVISION, MDLM_SHA256, sample_ar, sample_mdlm
from wassermark.encoders import MiniEncoder, Translator, MINILM, OPUS_DE, OPUS_RU
from wassermark.semantic import detect_order, order_key, watermark_order

AR = ("distilbert/distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa")
AR_SHA = "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"
INPUT_SHA = "83facfd82296818ef46efed7eb978a5581c40bb9bd695805b0eda939a2481dd3"
SOURCES = {"distilgpt2": AR, "mdlm": (MDLM_REPO, MDLM_REVISION),
           "minilm": MINILM, "en-de": OPUS_DE, "en-ru": OPUS_RU}
NEEDED = {
    "distilgpt2": "config.json model.safetensors tokenizer.json tokenizer_config.json generation_config.json merges.txt vocab.json",
    "mdlm": "model.safetensors",
    "minilm": "config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model",
    "opus": "config.json generation_config.json pytorch_model.bin source.spm target.spm tokenizer_config.json vocab.json",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(buf)
    return digest.hexdigest()


def fetch(model, root):
    """Fetch only pinned assets. Do not fetch or execute remote Python files."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    sub = root / model
    sub.mkdir(parents=True, exist_ok=True)
    name, rev = SOURCES[model]

    def retrieve(filename):
        dest = sub / filename
        if dest.exists():
            return
        url = f"https://huggingface.co/{name}/resolve/{rev}/{filename}"
        for attempt in range(4):
            try:
                with requests.get(url, timeout=(15, 75), stream=True) as resp:
                    if not resp.ok:
                        raise ValueError(f"status {resp.status_code}")
                    tmp = dest.with_name(dest.name + ".partial")
                    with tmp.open("wb") as fp:
                        for chunk in resp.iter_content(2**20):
                            fp.write(chunk)
                    tmp.replace(dest)
                return
            except (requests.RequestException, ValueError) as err:
                print(f"{model} {filename}: {type(err).__name__} (attempt {attempt+1})", flush=True)
                if attempt == 3:
                    raise RuntimeError(f"Download failed for {model}/{filename}") from None
                time.sleep(2**attempt)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(retrieve, NEEDED.get(model, NEEDED["opus"]).split()))
    if model in ("distilgpt2", "mdlm"):
        if sha(sub / "model.safetensors") != (AR_SHA if model == "distilgpt2" else MDLM_SHA256):
            raise ValueError("Generator checkpoint mismatch")
    print(model, rev, "ready", flush=True)
    return sub


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def repeat3(ids):
    triples = [tuple(ids[i:i+3]) for i in range(len(ids) - 2)]
    return 1 - len(set(triples)) / len(triples) if triples else 0.


def generate(name, rows, args):
    path = fetch(name, args.models)
    tok = Tokenizer.from_file(str(args.models / "distilgpt2" / "tokenizer.json"))
    prompts = np.asarray([tok.encode(row["prompt"]).ids[:16] for row in rows], dtype=np.int64)
    assert prompts.shape == (len(rows), 16)
    device = args.device
    x = torch.tensor(prompts, device=device).repeat_interleave(args.variants, dim=0)
    if name == "mdlm":
        net = MDLM.load(path, device)
        sampler, kwargs = sample_mdlm, dict(steps=8, boundaries=True)
    else:
        net = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True).to(device).eval()
        sampler, kwargs = sample_ar, {}
    kwargs.update(n_tokens=32, top_k=64, temperature=1.)
    sampler(net, x[:args.batch], seed=7100, **kwargs)
    sync(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    batches = []
    times = []
    for i in range(0, len(x), args.batch):
        start = time.perf_counter()
        draw = sampler(net, x[i:i+args.batch], seed=11731+i, **kwargs)
        sync(device)
        times.append(time.perf_counter()-start)
        batches.append(draw.ids)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else None
    ids = torch.cat(batches).cpu().tolist()
    assert all(len(seq) == 32 and max(seq) < 50256 for seq in ids)
    out = []
    for i, (prefix, seq) in enumerate(zip(x.cpu().tolist(), ids, strict=True)):
        out.append(dict(id=rows[i//args.variants]["id"], variant=i % args.variants,
                        prompt_ids=prefix, completion_ids=seq,
                        completion=tok.decode(seq), text=tok.decode(prefix+seq)))
    with (args.out / f"{name}.jsonl").open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    stats = dict(seconds=elapsed, batch_seconds=times, generated_tokens=len(ids)*32,
                 tokens_per_second=len(ids)*32/elapsed, peak_allocated_mib=peak,
                 repeat3=float(np.mean([repeat3(y) for y in ids])),
                 empty=sum(not r["completion"].strip() for r in out))
    print(name, "generation", stats, flush=True)
    return out, stats


def evaluate(views):
    # The first draw (and only the first) is used for the order method.
    src = views["en"][:, :, 0]
    results = []
    for seed in (2027, 2039, 2053):
        g = order_key(seed, src.shape[-1])
        for whiten in (True, False):
            permutations = [watermark_order(x, g, whiten=whiten) for x in src]
            assert all(sorted(p.tolist()) == list(range(len(p))) for p in permutations)
            for lang, view in views.items():
                target = view[:, :, 0]
                pos = [detect_order(x[p], g, whiten=whiten) for x, p in zip(target, permutations, strict=True)]
                neg = [detect_order(x, g, whiten=whiten) for x in target]
                for alpha in (.01, .001):
                    results.append(dict(lang=lang, seed=seed, whiten=whiten, alpha=alpha,
                                        n=len(pos), tp=sum(int(r.pvalue<=alpha) for r in pos),
                                        fp=sum(int(r.pvalue<=alpha) for r in neg),
                                        invalid=sum(int(not r.valid) for r in pos)))
    return results


def main(args):
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    assert sha(args.prompts) == INPUT_SHA
    rows = [json.loads(t) for t in args.prompts.read_text().splitlines()][:args.limit]
    assert len(rows) == len(set(r["id"] for r in rows)) and len(rows) % 12 == 0
    meta = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__, python=platform.python_version(), device=device,
                gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                batch=args.batch, variants=args.variants, examples=len(rows), sources=SOURCES)
    print(meta, flush=True)
    report = dict(metadata=meta, generators={}, translation={}, embedding={}, order={})

    def save():
        (args.out / "cards.json").write_text(json.dumps(report, indent=2)+"\n")

    data = {}
    for model in args.generators:
        raw, report["generators"][model] = generate(model, rows, args)
        data[model] = {"completion": {"en": [r["completion"] for r in raw]},
                       "text": {"en": [r["text"] for r in raw]}}
        save()
        gc.collect()
        torch.cuda.empty_cache()
    for lang in args.languages:
        mt = Translator(fetch("en-"+lang, args.models), device=device, half=False)
        sync(device)
        start = time.perf_counter()
        for model in data:
            for tag, payload in data[model].items():
                clean = payload["en"]
                payload[lang] = mt.translate(clean, batch_size=args.batch)
                (args.out / f"{model}-{tag}-{lang}.json").write_text(
                    json.dumps(payload[lang], ensure_ascii=False))
        sync(device)
        report["translation"][lang] = dict(seconds=time.perf_counter()-start)
        print(lang, "translations complete", report["translation"][lang], flush=True)
        save()
        del mt
        gc.collect()
        torch.cuda.empty_cache()
    encoder = MiniEncoder(fetch("minilm", args.models), device=device)
    encoder.encode(["A warmup sentence."] * args.batch, batch_size=args.batch)
    sync(device)
    for model in data:
        for tag, payload in data[model].items():
            bucket = f"{model}-{tag}"
            views = {}
            elapsed = {}
            for lang, texts in payload.items():
                start = time.perf_counter()
                x = encoder.encode(texts, batch_size=args.batch)
                sync(device)
                elapsed[lang] = time.perf_counter()-start
                views[lang] = x.reshape(len(rows)//12, 12, args.variants, -1)
            np.savez(args.out / (bucket+".npz"), **views)
            report["embedding"][bucket] = elapsed
            report["order"][bucket] = evaluate(views)
            save()
            print(bucket, "done", report["order"][bucket][:4], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--models", type=Path, default=Path("/kaggle/temp/wassermark/models"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--variants", type=int, default=4)
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--generators", nargs="+", default=["distilgpt2", "mdlm"])
    p.add_argument("--languages", nargs="*", default=["de"])
    main(p.parse_args())
