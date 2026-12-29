"""C3d, six matched variants and local sentence translations. Cache outside git."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time

from research.bilingual_prose.prepare import sha, translated
from research.content.geometry import split_text
from .corpus import HASHES, eligible, last_input_agrees, pathname, plain, signature
from .residual_experiment import PREFIX

SOURCE = "gpt3"
IDS = (1284, 1288, 1291, 1294, 1296, 1298, 1300, 1303)
VARIANTS = tuple(f"lex_{a}_order_{b}" for a in (40,60,80) for b in (40,100))


def sources(root):
    path = pathname(root, SOURCE)
    if sha(path) != HASHES[SOURCE]:
        raise ValueError(f"Different SEFD source {SOURCE}")
    entries = []
    occurrences = Counter()
    with path.open() as stream:
        for i, line in enumerate(stream):
            obj = json.loads(line)
            tag = signature(obj["prefix"].removeprefix(PREFIX))
            occurrences[tag] += 1
            if not 1280 <= i < 2112:
                continue
            src = plain(obj["gen_completion"])
            variants = [obj["paraphrase_outputs"][k] for k in VARIANTS]
            texts = [plain(v["output"]) for v in variants]
            if (eligible(src) and all(eligible(t) for t in texts)
                    and len({signature(t) for t in texts}) == 6
                    and all(last_input_agrees(src,v) for v in variants)):
                entries.append((tag, i, src, texts))
    chosen = [(i, s, t) for tag, i, s, t in entries if occurrences[tag] == 1]
    if len(chosen) != 268 or tuple(i for i, _, _ in chosen[:8]) != IDS:
        raise ValueError("Eligibility or assignment changed")
    return chosen[:8]


def prepare(root, models, cache):
    import torch

    torch.set_num_threads(1)
    cache.mkdir(exist_ok=True, parents=True)
    start = time.process_time()
    selected = sources(root)
    groups = [split_text(x) for _, _, options in selected for x in options]
    data = {"A":groups}
    manifest = dict(ids=IDS, source=HASHES[SOURCE], variants=VARIANTS)
    for view, direction in zip("BC", ("en-ru","ru-en"), strict=True):
        groups, stats = translated(groups, models/direction, direction)
        gc.collect()
        data[view] = groups
        print(view,stats,flush=True)
        manifest[view] = stats
        (cache / f"views-{view}.json").write_text(json.dumps(data, ensure_ascii=False))
        manifest[view]["digest"] = sha(cache / f"views-{view}.json")
    audit = []
    for j, (i, ref, _) in enumerate(selected):
        t = 6*j+j%6
        audit.append(dict(id=i, reference=ref, **{k:" ".join(data[k][t]) for k in data}))
    (cache / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    manifest["cpu_s"] = time.process_time() - start
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("seconds",manifest["cpu_s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root","models","cache"):
        ap.add_argument(name, type=Path)
    prepare(**vars(ap.parse_args()))
