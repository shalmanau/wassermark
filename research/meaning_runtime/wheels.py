"""Retrieve only the explicitly pinned wheels used by the private offline bundle."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


def download(target: Path):
    target.mkdir(exist_ok=True, parents=True)
    for row in json.loads(Path(__file__).with_suffix(".json").read_bytes()):
        name = row["filename"]
        if not (
            name.endswith(".whl")
            and Path(name).name == name
            and row["url"].startswith("https://files.pythonhosted.org/packages/")
        ):
            raise ValueError("Invalid wheel record")
        dest = target / name
        if not dest.is_file():
            with urlopen(row["url"], timeout=90) as r:
                body = r.read()
            if sha256(body).hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected digest for {name}")
            dest.write_bytes(body)
        if sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Local wheel changed: {name}")
        print(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    download(p.parse_args().target)
