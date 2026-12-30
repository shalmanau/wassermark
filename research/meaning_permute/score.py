"""One local, fixed acceptability model for S90. No automatic download."""
import argparse
import hashlib
import json
from pathlib import Path

from research.meaning_lab.grammar import rate
from .pilot import dump

DIGESTS = {
    "model.safetensors":"cec7e00477917a3d0817e9453a4d6536323b86fa3b7b8fb70c353bfb9dca9243",
    "tokenizer.json":"c166ae391d765915521dce27bf940cc9c7bff5050260f652f9327a7df1b9cd56",
    "config.json":"89e241628579e9d048393efa8c0dd17cf892481ddf8dc534fd1918d5edb40fcb",
}


def evaluate(model, rows):
    for name, digest in DIGESTS.items():
        with (model/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Different {name}")
    ru = [r for r in rows if r["doc"].startswith("ru-")]
    values = rate([r[key] for r in ru for key in ("from", "to")], model)
    return {r["id"]: [values[r["from"]], values[r["to"]]] for r in ru}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    dump(args.output, evaluate(args.model, json.loads(args.pairs.read_bytes())))
