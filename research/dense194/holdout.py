"""Reproduce the exact S154 shuffle and enforce the coordinator's allocation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import subprocess
import sys


def run(parquet, reference, out):
    expected = [json.loads(line)["id"] for line in reference.read_text().splitlines()]
    assert len(expected) == 640
    with TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "sequence.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.meaning_native.dataset",
                str(parquet),
                str(path),
                "--exact",
                "--seed",
                "20108",
                "--size",
                "700",
            ],
            check=True,
        )
        lines = path.read_text().splitlines()
        ids = [json.loads(line)["id"] for line in lines]
        assert len(ids) == len(set(ids)) == 700 and ids[:640] == expected
        out.write_text("\n".join(lines[640:]) + "\n")
    print("verified 640 ids, 60 reserved", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
