"""Compose a private Kaggle notebook from an explicit file allowlist.

The Kaggle CLI does authentication, outside the build directory.
"""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib


def build(dest, account, slug, entry, files, args, data=None, deps=(), sources=(), cpu=False, tpu=False, post=None):
    if cpu and tpu:
        raise ValueError("CPU and TPU are mutually exclusive")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,59}", slug):
        raise ValueError("use a lowercase Kaggle slug of 5–60 characters")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", account):
        raise ValueError("Kaggle account must be a plain username")
    if dest.exists() and any(x.name not in {"kernel-metadata.json", "run.ipynb"}
                             for x in dest.iterdir()):
        raise ValueError("build directory must contain no unrelated files")
    dest.mkdir(parents=True, exist_ok=True)
    package = {}
    for name in [entry, *files]:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix not in (".py", ".json"):
            raise ValueError(f"unsafe source: {name}")
        package[path.as_posix()] = path.read_bytes()
        if path.suffix == ".py":
            ast.parse(package[path.as_posix()])
    for name, src in (data or {}).items():
        if not re.fullmatch(r"[a-z0-9_-]+\.(jsonl|json|npz|npy|csv|txt)", name):
            raise ValueError("unsafe data filename")
        package[name] = Path(src).read_bytes()
    if any(re.search(rb"KGAT_|github_pat_|ghp_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{26,}", b)
           for b in package.values()):
        raise ValueError("possible credential in input, refusing to bundle")
    manifest = {n: hashlib.sha256(b).hexdigest() for n, b in package.items()}
    encoded = {n: base64.b64encode(zlib.compress(b, 9)).decode() for n, b in package.items()}
    setup = """import os, sys, pathlib, hashlib, subprocess, base64, zlib, json
root = pathlib.Path("/kaggle/temp/wassermark")
root.mkdir(parents=True, exist_ok=True)
os.environ.update(PYTHONPATH=str(root / 'src') + ':' + str(root),
                  USE_TF='0', USE_FLAX='0', HF_HUB_DISABLE_TELEMETRY='1',
                  TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
"""
    setup += f"files = {encoded!r}\nmanifest = {manifest!r}\n"
    setup += """for name, data in files.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    b = zlib.decompress(base64.b64decode(data))
    assert hashlib.sha256(b).hexdigest() == manifest[name]
    path.write_bytes(b)
pathlib.Path("source_manifest.json").write_text(json.dumps(manifest, indent=2))
print('Checked', len(files), 'files')
"""
    if deps:
        setup += f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *{list(deps)!r}], check=True)\n"
    exec_code = f"subprocess.run([sys.executable, '-u', str(root / {entry!r}), *{args!r}], cwd='/kaggle/working', check=True)\n"
    stages = [setup, exec_code]
    if post is not None:
        extra = post["entry"]
        if extra not in files or not extra.endswith(".py") or not isinstance(post["args"], list):
            raise ValueError("post-check must be an allowlisted Python source with explicit arguments")
        stages.append(f"subprocess.run([sys.executable, '-u', str(root / {extra!r}), *{post['args']!r}], cwd='/kaggle/working', check=True)\n")
    cells = [{"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": code.splitlines(keepends=True)}
             for code in stages]
    notebook = {"nbformat": 4, "nbformat_minor": 4, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells}
    metadata = dict(id=account + "/" + slug, title=slug.replace("-", " ").title(),
                    code_file="run.ipynb", language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=not (cpu or tpu), enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=list(sources))
    if tpu:
        metadata["enable_tpu"] = True
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    (dest / "run.ipynb").write_text(json.dumps(notebook))
    print("Private notebook", slug, len(package), "sources,", (dest/"run.ipynb").stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("user")
    p.add_argument("slug")
    p.add_argument("config", type=Path)
    p.add_argument("--data", nargs=2, action="append", default=[], metavar=("NAME", "LOCAL"))
    target = p.add_mutually_exclusive_group()
    target.add_argument("--tpu", action="store_true", help="Request a TPU rather than a GPU")
    target.add_argument("--cpu", action="store_true", help="Run without an accelerator")
    a = p.parse_args()
    build(a.dest, a.user, a.slug, data=dict(a.data), cpu=a.cpu, tpu=a.tpu, **json.loads(a.config.read_text()))
