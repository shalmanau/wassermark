"""Export a set of independently trained observables into a runtime resource."""

import argparse
import json
from pathlib import Path


def emit(path, key, out):
    chosen = json.loads(path.read_bytes())[key]
    assert len(set(chosen)) == len(chosen)
    out.write_text(
        json.dumps(sorted(chosen), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("key")
    p.add_argument("out", type=Path)
    emit(**vars(p.parse_args()))
