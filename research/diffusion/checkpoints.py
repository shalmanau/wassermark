"""Atomic per-batch checkpoints for the long CPU run of H2b.

No pickle. Batch timings measure original inference and synchronization only.
Separate cache entries for each stage, arm and input slice prevent duplicates
after a restart. Incompatible input or code changes fail closed.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cards import fetch, sync, repeat3, sha
from scripts.prepare_card_prompts import sample as c1_sample
from wassermark import diffusion, encoders
from research.diffusion import align, controls


def _digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


class Checkpoints:
    def __init__(self, path: Path, params):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.check("manifest", params)
        self.hits, self.misses = 0, 0
        self.elapsed = {}

    @classmethod
    def open(cls, args, meta, runner):
        files = [Path(m.__file__) for m in (align, controls, diffusion, encoders)] + [Path(__file__), Path(runner)]
        deps = {f.name: sha(f) for f in files}
        deps.update({fn.__name__: _digest(inspect.getsource(fn)) for fn in (fetch, sync, repeat3, c1_sample)})
        for package in ("sentencepiece", "sacremoses", "safetensors"):
            try:
                deps[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                deps[package] = None
        return cls(args.out / "checkpoints", dict(runtime=meta, scripts=deps,
                                                 tables=sha(args.tables) if args.tables else None,
                                                 threads=torch.get_num_threads()))

    def check(self, name, obj):
        path = self.path / f"{name}.json"
        if path.exists():
            if _digest(json.loads(path.read_text())) != _digest(obj):
                raise ValueError(f"Different {name} in {self.path}. Use another --out directory.")
            return
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(path)

    def take(self, stage, name, inputs, compute):
        """Cache a dict of arrays, validating input identity and the NPZ CRC."""
        folder = self.path / stage
        folder.mkdir(exist_ok=True)
        path = folder / f"{name}.npz"
        signature = _digest(inputs)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data["_signature"]) != signature:
                    raise ValueError(f"Inputs changed for {path}")
                result = {k: data[k] for k in data.files if not k.startswith("_")}
                seconds = float(data["_seconds"])
            self.hits += 1
        else:
            t0 = time.perf_counter()
            result = compute()
            seconds = time.perf_counter() - t0
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(stream, _signature=signature, _seconds=seconds, **result)
            tmp.replace(path)
            self.misses += 1
            print(f"{stage} {name} {seconds:.2f} s", flush=True)
        self.elapsed[stage] = self.elapsed.get(stage, 0.) + seconds
        return result

    def draw(self, label, offset, prompt, seed, device, observe, sampler):
        def compute():
            trace = controls.Trace() if observe is not None else None
            before = time.perf_counter()
            sample = sampler(trace)
            sync(device)
            duration = time.perf_counter() - before
            peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else 0.
            result = {"duration": duration, "peak": peak}
            for key, tensor in vars(sample).items():
                result[key] = tensor.cpu().numpy()
            if trace:
                result["steps"] = len(trace.steps)
                for j, state in enumerate(trace.steps):
                    for k, tensor in enumerate(state):
                        result[f"t{j}_{k}"] = tensor.cpu().numpy()
            return result

        item = self.take("draw", f"{label}-{offset:05d}", [seed, prompt.tolist()], compute)

        def tensor(name):
            return torch.as_tensor(item[name], device=device)

        if observe is not None:
            for j in range(int(item["steps"])):
                observe.steps.append(tuple(tensor(f"t{j}_{k}") for k in range(4)))
        return (diffusion.Sample(tensor("ids"), tensor("kl"), tensor("base_nll")),
                float(item["duration"]), float(item["peak"]))
