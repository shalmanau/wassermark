"""Reproduce the two blinded S169 review panels and the separate editing task.

Deliver only the individual panel to each reviewer. Never include the key or
original filenames. See REVIEW.md for the decision rule fixed before testing.
"""

import argparse
import json
import random
import re
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path


def words(s):
    return re.findall(r"\w+|[^\w\s]", s)


def side(tokens):
    return " ".join(tokens) or "∅"


def aligned(a, b):
    """Align the same way for both arms. Side assignment is for the whole case."""
    x, y = words(a), words(b)
    seq = SequenceMatcher(None, x, y, autojunk=False)
    differences = []
    for group in seq.get_grouped_opcodes(n=2):
        changed = [op for op in group if op[0] != "equal"]
        if not changed:
            continue
        i, j = changed[0][1], changed[0][3]
        p, q = changed[-1][2], changed[-1][4]
        differences.append((i, p, j, q))
    return x, y, differences


def render(a, b):
    x, y, spans = aligned(a, b)
    # An insertion and the corresponding deletion are both visible. Include
    # a whole merged article so the reader need not infer its larger context.
    marked, ranges = [], []
    cursor = 0
    for index, (i, p, j, q) in enumerate(spans, 1):
        assert x[cursor:i] == y[(spans[index - 2][3] if index > 1 else 0) : j]
        marked += x[cursor:i]
        pos = len(marked)
        marked.append(f"⟦{index:02} A: {side(x[i:p])} | B: {side(y[j:q])}⟧")
        start = max(pos - 13, 0)
        if ranges and start <= ranges[-1][1] + 4:
            start = ranges.pop()[0]
        ranges.append((start, pos + 14))
        cursor = p
    marked.extend(x[cursor:])
    assert x[cursor:] == y[(spans[-1][3] if spans else 0) :]
    return " ".join(marked), "\n…\n".join(" ".join(marked[i:j]) for i, j in ranges), len(spans)


def lines(path):
    return [json.loads(t) for t in path.read_text().splitlines()]


def emit(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(s):
    return sha256(s.encode()).hexdigest()


def split_peers(versions, rng):
    """Match the two writers on review depth and balance the reviewers.

    One blind reviewer per writer, opposite assignments on common articles.
    Ten shared documents receive two reviews for each available output.
    """
    ids = sorted(set(versions["local"]) | set(versions["comparison"]))
    rng.shuffle(ids)
    allocation = [[], []]
    for k, did in enumerate(ids):
        for j, arm in enumerate(("local", "comparison")):
            if did in versions[arm]:
                for target in [0, 1] if k < 10 else [(k + j) % 2]:
                    allocation[target].append((arm, did))
    return allocation


def generate(source, local, control, out, seed, peer=False):
    rng = random.Random(seed)
    documents = {row["id"]: row["text"] for row in lines(source)}
    observed = lines(local / "metrics.jsonl")
    if peer:
        other = lines(control / "metrics.jsonl")
    else:
        other = json.loads((control / "summary.json").read_text())
    for arm in (observed, other):
        assert len(arm) == len(documents) and {r["id"] for r in arm} == documents.keys()
    versions = {
        "local": {
            r["id"]: local / (r["id"] + ".raw0.txt") for r in observed if r["trials"]["raw0"]["ok"]
        },
        "comparison": (
            {r["id"]: control / (r["id"] + ".raw0.txt") for r in other if r["trials"]["raw0"]["ok"]}
            if peer else {r["id"]: control / (r["id"] + ".txt") for r in other if r["clean"]}
        ),
    }
    out.mkdir(exist_ok=False, parents=True)
    if peer:
        allocation = split_peers(versions, rng)
    else:
        allocation = [[], []]
        key = {}
        for family, pairs in versions.items():
            ids = sorted(pairs)
            rng.shuffle(ids)
            shared = min(len(ids), 10 if family == "local" else 4)
            for k, did in enumerate(ids):
                for target in [0, 1] if k < shared else [(k - shared) % 2]:
                    allocation[target].append((family, did))
    codes = iter(rng.sample(range(1000, 9999), sum(map(len, allocation))))
    for reviewer, articles in zip(("one", "two"), allocation, strict=True):
        folder = out / reviewer
        folder.mkdir()
        rng.shuffle(articles)
        template = []
        for family, did in articles:
            case = str(next(codes))
            a = documents[did]
            b = versions[family][did].read_text()
            side_b = bool(rng.getrandbits(1))
            if not side_b:
                a, b = b, a
            merged, brief, n = render(a, b)
            assert n
            for suffix, text in [("A", a), ("B", b), ("context", merged), ("brief", brief)]:
                (folder / f"{case}.{suffix}.txt").write_text(text)
            key[case] = dict(
                arm=family,
                id=did,
                output="B" if side_b else "A",
                reviewer=reviewer,
                groups=n,
                shaA=digest(a),
                shaB=digest(b),
            )
            template.append(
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
        emit(folder / "template.json", template)
    change = out / "change"
    change.mkdir()
    edits, guide = {}, []
    ids = sorted(versions["local"])
    rng.shuffle(ids)
    for code, did in zip(rng.sample(range(1000, 9999), len(ids)), ids, strict=True):
        case = str(code)
        (change / f"{case}.txt").write_text(versions["local"][did].read_text())
        edits[case] = did
        guide.append(dict(case=case, word=["", ""], phrase=["", ""]))
    emit(change / "template.json", guide)
    emit(out / "assignment.json", dict(seed=seed, key=key, edits=edits))
    print("review panels", list(map(len, allocation)), "edit panel", len(edits))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for item in ("source", "local", "control", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--seed", type=int, default=169318)
    p.add_argument("--peer", action="store_true")
    generate(**vars(p.parse_args()))
