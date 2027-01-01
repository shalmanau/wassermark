"""A separate known-length reference, with success required before corruption."""

import argparse
import json
from pathlib import Path
import random

from research.meaning_native.upstream import once
from research.meaning_baseline106.runner import MODEL_SHA, verify, upstream, read
from research.holdout198.attacks import local


def main():
    parser = argparse.ArgumentParser()
    for name in ("checkout", "bert", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--n", type=int, default=80)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for model, digest in MODEL_SHA.items():
        verify(args.bert / model, digest)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ctor = upstream(args.checkout)
    sender, receiver = ctor(str(args.bert)), ctor(str(args.bert))
    rows = []
    for i, d in enumerate(map(json.loads, args.source.read_text().splitlines())):
        if i >= args.n:
            break
        did = d["id"]
        msg = random.Random(154000 + int(did)).randbytes(4)
        metrics, t = once(sender, receiver, d["text"], msg)
        metrics["id"] = did
        if metrics["clean"]:
            bits = format(int.from_bytes(msg, "big"), "032b")
            for k, changed in local(t, did).items():
                result = read(receiver, changed, 32)["bits"]
                metrics[k] = (
                    "ok"
                    if result == bits
                    else ("wrong" if len(result) == 32 else "short")
                )
        rows.append(metrics)
        (args.dest / (did + ".txt")).write_text(t)
        (args.dest / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(i + 1, flush=True)


if __name__ == "__main__":
    main()
