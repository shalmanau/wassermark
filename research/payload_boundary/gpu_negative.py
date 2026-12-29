"""Known-8 validation with twelve unused S38-G reader keys."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

from research.payload_boundary.negative import compute, report
from wassermark.prose_generate import vocabulary

KEYS = tuple(380501+i for i in range(12))
PANELS = ("first","second")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=PANELS+("merge",))
    for k in ("vocab","source","cache","output"):
        parser.add_argument(k,type=Path)
    opt = parser.parse_args()
    for i,tag in enumerate(PANELS):
        keys = KEYS[6*i:6*(i+1)]
        if opt.task==tag:
            compute(vocabulary(opt.vocab),opt.source,opt.cache/tag,keys)
            return
    joined, metadata = [], {}
    for i,tag in enumerate(PANELS):
        part = opt.cache/tag
        keys = KEYS[6*i:6*(i+1)]
        if json.loads((part/"params.json").read_bytes())["keys"]!=list(keys):
            raise ValueError("S38-GN cache key mismatch")
        spec, _ = report(part,keys,216)
        metadata[tag] = spec["files"]
        joined.extend(spec["observations"])
    if len(joined)!=432:
        raise ValueError("incomplete panel")
    opt.output.write_text(json.dumps(dict(metadata=metadata,observations=joined),indent=2)+"\n")
    print("S38-GN complete", len(joined),flush=True)


if __name__=="__main__":
    main()
