"""Generate three masked panels without giving the reviewer our lookup table."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from research.meaning_native.panels import emit, render, digest, split_peers, lines
from wassermark.meaning_text import _pieces


def fragments(text):
    p = _pieces(text)
    by = defaultdict(list)
    for i, g in enumerate(p.groups):
        by[g].append(i)
    for indices in by.values():
        if 7 <= len(indices) <= 40:
            body = text[p.starts[indices[0]] : p.ends[indices[-1]]]
            if (
                "\n" not in body
                and text.count(body) == 1
                and sum(p.tokens[i].isalpha() and len(p.tokens[i]) > 3 for i in indices)
                >= 5
            ):
                yield body


def run(root, output, seed):
    texts = {r["id"]: r["text"] for r in lines(root / "test.jsonl")[:80]}
    versions = dict(local={}, comparison={}, masked={})
    for i in range(len(texts)):
        d = json.loads((root / "study" / f"{i:03d}-1000.metrics").read_bytes())
        did = d["id"]
        assert digest(texts[did]) == d["sha"]
        for k, m in (("local", "new"), ("comparison", "old")):
            r = d["trials"][m + "-raw0"]
            if r["clean"] == "ok":
                t = (root / "study" / f"{did}-{m}.txt").read_text()
                assert digest(t) == r["sha"]
                versions[k][did] = t
    ctrl = json.loads((root / "upstream" / "summary.json").read_bytes())
    for c in ctrl:
        if c["clean"]:
            did = c["id"]
            versions["masked"][did] = (root / "upstream" / (did + ".txt")).read_text()
    return assign(texts, versions, output, seed)


def assign(texts, versions, output, seed):
    output.mkdir(exist_ok=False, parents=True)
    rng = Random(seed)
    panels = split_peers(versions, rng)
    third = sorted(versions["masked"])
    rng.shuffle(third)
    for i, did in enumerate(third):
        for slot in [0, 1] if i < 4 else [i % 2]:
            panels[slot].append(("masked", did))
    codes = iter(rng.sample(range(1000, 9999), sum(map(len, panels))))
    key = {}
    for name, pairs in zip(("one", "two"), panels):
        out = output / name
        out.mkdir()
        blank = []
        rng.shuffle(pairs)
        for arm, did in pairs:
            case = str(next(codes))
            a, b = texts[did], versions[arm][did]
            right = bool(rng.getrandbits(1))
            if not right:
                a, b = b, a
            merged, brief, n = render(a, b)
            assert n
            for suffix, data in [
                ("A", a),
                ("B", b),
                ("brief", brief),
                ("context", merged),
            ]:
                (out / f"{case}.{suffix}.txt").write_text(data)
            key[case] = dict(
                arm=arm,
                id=did,
                output="B" if right else "A",
                reviewer=name,
                groups=n,
                shaA=digest(a),
                shaB=digest(b),
            )
            blank.append(
                dict(
                    case=case,
                    meaning=[],
                    a_major=[],
                    b_major=[],
                    a_minor=[],
                    b_minor=[],
                    notes="",
                    reviewed=False,
                )
            )
        emit(out / "template.json", blank)
    ids = sorted(set(versions["local"]) | set(versions["comparison"]))
    rng.shuffle(ids)
    key_edits = {}
    omitted = []
    guide = []
    for case, did in zip(rng.sample(range(1000, 9999), len(ids)), ids):
        same = set(fragments(texts[did]))
        for arm in ("local", "comparison"):
            if did in versions[arm]:
                same &= set(fragments(versions[arm][did]))
        if not same:
            omitted.append(did)
            continue
        chunk = rng.choice(sorted(same))
        key_edits[str(case)] = did
        guide.append(dict(case=str(case), text=chunk, word=["", ""], phrase=["", ""]))
    (output / "change").mkdir()
    emit(output / "change" / "template.json", guide)
    emit(
        output / "assignment.json",
        dict(seed=seed, key=key, edits=key_edits, missing=omitted),
    )
    print("counts", list(map(len, panels)), len(guide), len(omitted))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=198416)
    run(**vars(p.parse_args()))
