"""Fresh isolated standard-library process for every read, only a UTF-8 string on stdin."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import time
from statistics import median

from research.meaning_native.panels import emit, lines

from .confirmation import messages


def receive(reader, text, directory):
    now = time.monotonic()
    p = subprocess.run(
        [sys.executable, "-IS", str(reader)], cwd=directory, input=text.encode("utf-8"),
        capture_output=True, timeout=30, check=False,
    )
    elapsed = time.monotonic() - now
    if p.returncode:
        if p.stdout or "не найдено" not in p.stderr.decode("utf-8"):
            raise RuntimeError("The isolated reader failed")
        return None, elapsed
    return p.stdout.decode("utf-8").removesuffix("\n"), elapsed


def verify(reader, folder, source, output):
    original = {r["id"]: r["text"] for r in lines(source)}
    rows = lines(folder / "metrics.jsonl")
    assert len(rows) == len(original) == 40
    results = {}
    controls = 0
    elapsed = []
    with TemporaryDirectory() as tmp:
        application = Path(tmp) / "read.pyz"
        application.write_bytes(reader.read_bytes())
        for row in rows:
            i = row["id"]
            controls += receive(application, original[i], tmp)[0] is not None
            assert set(row["trials"]) in ({"raw0", "ru"}, set(dict(messages(i))))
            for key, message in messages(i):
                if key not in row["trials"]:
                    continue
                t = row["trials"][key]
                if not t["ok"]:
                    continue
                text = (folder / f"{i}.{key}.txt").read_text()
                assert hashlib.sha256(text.encode()).hexdigest() == t["sha256"]
                vals = results.setdefault(key, dict(copy=0, retyped=0))
                retyped = " ".join(text.lower().replace("ё", "е").split())
                for mode, value in (("copy", text), ("retyped", retyped)):
                    found, seconds = receive(application, value, tmp)
                    if found != message:
                        raise AssertionError((i, key, mode))
                    vals[mode] += 1
                    elapsed.append(seconds)
            assert set(Path(tmp).iterdir()) == {application}
    report = dict(
        reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),
        reader_bytes=reader.stat().st_size,
        n=len(rows), untouched_original_matches=controls, confirmed=results,
        fresh_processes=len(elapsed) + len(rows), median_fresh_ms=median(elapsed) * 1000,
    )
    print(report)
    emit(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reader", "folder", "source", "output"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
