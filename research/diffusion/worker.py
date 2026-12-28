"""Single-threaded companion for a frozen local pilot.py --checkpoint run.

The replay and paired stages only write their own directory. Publish creates
hard links for completed whole batches and never overwrites an existing file.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
from types import SimpleNamespace
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from research.diffusion import pilot
from research.diffusion.checkpoints import Checkpoints
from research.diffusion.controls import Mark, Trace, METHODS, calibrate

OFFSETS = (240, 192, 144)
OPTIONS = dict(n_tokens=32, steps=16, top_k=64, temperature=1., boundaries=True)
BATCH = 48
CHECK = "calibration-clean-0-00000.npz"


def schedule():
    yield "paired-clean-0", "clean", 0
    for key in pilot.SEEDS:
        order = list(METHODS)
        random.Random(4242+key).shuffle(order)
        for method in order:
            yield f"paired-{method}-{key}", method, key


def read(path):
    return json.loads(path.read_text())


def open_cache(args):
    root = args.run/"checkpoints"
    if not (root/"manifest.json").is_file() or args.run.resolve() == args.out.resolve():
        raise ValueError("Use a separate --out and an existing primary checkpoint directory")
    meta = dict(model="mdlm", seed_keys=pilot.SEEDS, smoke=False, batch=BATCH, device="cpu",
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                packages={name: importlib.metadata.version(name)
                          for name in ("transformers", "tokenizers", "pyarrow", "scipy")}, gpu=None)
    if torch.get_num_threads() != 1:
        raise ValueError("This worker needs exactly one torch thread")
    store = Checkpoints.open(SimpleNamespace(out=args.out, tables=args.tables), meta, pilot.__file__)
    if read(store.path/"manifest.json") != read(root/"manifest.json"):
        raise ValueError("Main run and worker differ in code, library versions, hardware type or tables")
    inputs = dict(sources=pilot.sha(args.run/"sources.json"), tables=pilot.sha(args.tables))
    if inputs != read(root/"inputs.json"):
        raise ValueError("Source IDs or tables changed")
    store.check("inputs", inputs)
    trace = root/"draw/trace-00000.npz"
    plan = read(args.calibration)
    if ((plan["source_sha256"], plan["table_sha256"], plan["trace_sha256"])
            != (inputs["sources"], inputs["tables"], pilot.sha(trace)) or not plan["all_reached"]):
        raise ValueError("Use the calibration replay of the exact CPU trace")
    store.check("worker", dict(worker_sha256=pilot.sha(Path(__file__)), plan_sha256=pilot.sha(args.calibration),
                               offsets=OFFSETS, options=OPTIONS, schedule=list(schedule())))
    return store, plan


def equal_draw(a, b):
    fields = ("_signature", "ids", "kl", "base_nll")
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        if not all(x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and
                   x[k].tobytes() == y[k].tobytes() for k in fields):
            raise ValueError(f"Different draw: {a.name}")
        return int(x["ids"].size)


def verify(args, store):
    original = args.run/"checkpoints/draw"/CHECK
    replay = store.path/"draw"/CHECK
    tokens = equal_draw(original, replay)
    if tokens != 48*32:
        raise ValueError("Expected 1,536 matched positions")
    result = dict(name=CHECK, original_sha256=pilot.sha(original), replay_sha256=pilot.sha(replay),
                  positions=tokens, bitwise_equal=["ids", "kl", "base_nll", "_signature"])
    if args.stage != "check" and read(args.out/"replay.json")["match"] != result:
        raise ValueError("Prior replay not confirmed")
    return result


def load_trace(args):
    trace = Trace()
    with np.load(args.run/"checkpoints/draw/trace-00000.npz", allow_pickle=False) as x:
        if int(x["steps"]) != 16:
            raise ValueError("Wrong number of steps")
        for i in range(16):
            trace.steps.append(tuple(torch.from_numpy(x[f"t{i}_{k}"]) for k in range(4)))
    return trace


def publish(args, store):
    manifest = read(args.out/"paired.json")
    expected = {f"{label}-{offset:05d}.npz" for label, _, _ in schedule() for offset in OFFSETS}
    if set(manifest["batches"]) != expected or not manifest["complete"]:
        raise ValueError("Only a complete worker set is publishable")
    current = args.run/"checkpoints/draw"
    result = {}
    for name in sorted(expected):
        src, dst = store.path/"draw"/name, current/name
        if pilot.sha(src) != manifest["batches"][name]["sha256"]:
            raise ValueError("Unexpected file change")
        if dst.with_suffix(".partial").exists():
            raise RuntimeError("The main process is writing the same batch, retry after completion")
        try:
            os.link(src, dst)
            status = "linked"
        except FileExistsError:
            equal_draw(src, dst)
            status = "already_linked" if src.samefile(dst) else "independently_equal"
        result[name] = dict(status=status, sha256=pilot.sha(dst))
    pilot.save(args.out/"published.json", result)
    print("Verified", len(result), "paired checkpoints", flush=True)


def draw(store, net, prompts, label, offset, seed, bias=None):
    prompt = prompts[offset:offset+BATCH]
    if prompt.shape != (48, 16):
        raise ValueError("Never split a batch or change prefix length")

    def sampler(trace):
        return pilot.sample_mdlm(net, prompt, seed=seed+offset, bias=bias, observe=trace, **OPTIONS)

    result, duration, _ = store.draw(label, offset, prompt, seed+offset, "cpu", None, sampler)
    if (result.ids.shape != (BATCH, 32) or result.ids.min() < 0 or result.ids.max() >= 50256
            or not torch.isfinite(result.kl).all() or not torch.isfinite(result.base_nll).all()):
        raise ValueError("Invalid checkpoint")
    return duration


@torch.inference_mode()
def run(args):
    t0, c0 = time.perf_counter(), time.process_time()
    store, plan = open_cache(args)
    if args.stage != "check":
        verify(args, store)
    if args.stage == "publish":
        return publish(args, store)
    split = read(args.run/"sources.json")
    prompts = {k: torch.tensor([r["prompt_ids"] for r in v]) for k, v in split.items()}
    net = pilot.MDLM.load(pilot.fetch("mdlm", args.models), device="cpu")
    if args.stage == "check":
        duration = draw(store, net, prompts["calibration"], "calibration-clean-0", 0, 89987)
        result = dict(match=verify(args, store), batch_seconds=duration, wall_seconds=time.perf_counter()-t0,
                      process_cpu_seconds=time.process_time()-c0, read_cached=bool(store.hits))
        pilot.save(args.out/"replay.json", result)
        print("Verified", result, flush=True)
        return
    trace = load_trace(args)
    tokenizer = args.models/"distilgpt2/tokenizer.json"
    if pilot.sha(tokenizer) != pilot.TOKENIZER_SHA:
        raise ValueError("Tokenizer differs")
    tok = Tokenizer.from_file(str(tokenizer))
    with np.load(args.tables, allow_pickle=False) as x:
        tables = dict(x)
    report = dict(complete=False, batches={}, initializations={}, offsets=OFFSETS)
    for label, method, key in schedule():
        ts = time.perf_counter()
        mark = bias = None
        if method != "clean":
            mark = Mark(method, key, tables, tok, "cpu")
            delta = calibrate(trace, mark)["delta"]
            if delta != plan["calibration"][f"{method}-{key}"]["delta"]:
                raise ValueError("Clean calibration did not reproduce")
            bias = mark.bias(delta)
        report["initializations"][label] = time.perf_counter()-ts
        for offset in OFFSETS:
            elapsed = draw(store, net, prompts["paired"], label, offset, 45591, bias)
            name = f"{label}-{offset:05d}.npz"
            report["batches"][name] = dict(sha256=pilot.sha(store.path/"draw"/name), seconds=elapsed)
            pilot.save(args.out/"paired.json", report)
        del mark, bias
    report.update(complete=True, wall_seconds=time.perf_counter()-t0, process_cpu_seconds=time.process_time()-c0,
                  hits=store.hits, misses=store.misses, inference_seconds=store.elapsed["draw"])
    pilot.save(args.out/"paired.json", report)
    print("Ready for publish", len(report["batches"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "paired", "publish"))
    for name in ("run", "out", "models", "tables"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path(__file__).with_name("trace_calibration.json"))
    run(p.parse_args())
