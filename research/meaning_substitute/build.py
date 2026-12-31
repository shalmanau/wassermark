"""Reconstruct the lexical model from verified local public corpus inputs."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys


DIGESTS = {
    "nmt": "d2f59c343b79ab073b280352ddc3acbd644555bd36215e1928bca15c31ab192d",
    "wiki": "f480c34cd725c63ce276a322ac2f06aa97c3b356c4574a94fb5a273a1501857b",
    "graph": "a4ffa361ded38379b55b2e8f108817fe3291169000f635bbadb1a8c401e95972",
    "spans": "e74abe564db8662451a679d090f05621fc4c4e65dddd2bd4b84a9a6046439512",
    "navec": "f07270833d78523edc5781538d67038e95b43975e4a7ae757c693b687f9cbfca",
    "base": "abb1f76d7f5d4fcfa9b406ee5b6cc7ae46edb4f30166fcc15e957fa07a4f861b",
    "frames": "61bc56820c6af3e189de2753cde8d40ccd8e97b84d4b341d2e6379b880985d89",
    "trained": "49d001a9ceefb314f865762c6f310e5bf01b5b82b3c867fceef22ce18e8a76ec",
}


def verify(key, path):
    with path.open("rb") as f:
        actual = file_digest(f, "sha256").hexdigest()
    if actual != DIGESTS[key]:
        raise ValueError(f"Unexpected SHA-256 for {key} {path}, got {actual}")
    print(f"{key} {actual}", flush=True)


def run(stage, *args):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "1"
    subprocess.run(
        [sys.executable, "-m", f"research.meaning_substitute.{stage}", *args],
        check=True,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s87", "nmt", "wiki", "navec", "output"):
        parser.add_argument(name, type=Path)
    opt = parser.parse_args()
    graph = opt.s87 / "graph.json"
    spans = opt.s87 / "spans.json"
    for k, path in [
        ("nmt", opt.nmt),
        ("wiki", opt.wiki),
        ("navec", opt.navec),
        ("graph", graph),
        ("spans", spans),
    ]:
        verify(k, path)
    out = opt.output
    out.mkdir(parents=True, exist_ok=False)
    base = out / "v1"
    enhanced = out / "v3"
    base.mkdir()
    enhanced.mkdir()
    profile = out / "profile.json.gz"
    run("train", opt.nmt, opt.wiki, profile)
    run("fit", graph, spans, profile, opt.navec, base / "substitute.json.gz")
    verify("base", base / "substitute.json.gz")
    run("samples", opt.s87, base, opt.wiki, base, "--no-t5")
    run("broad", graph, base, opt.wiki, base / "train.jsonl", enhanced)
    run("frames", opt.nmt, opt.wiki, base, enhanced / "profile.json.gz")
    verify("frames", enhanced / "profile.json.gz")
    run("calibrate", graph, base / "train.jsonl", base, enhanced, enhanced, "--skip-cv")
    verify("trained", enhanced / "substitute.json.gz")
    shutil.copyfile(graph, enhanced / "graph.json")
    print(f"Model folder {enhanced}")


if __name__ == "__main__":
    main()
