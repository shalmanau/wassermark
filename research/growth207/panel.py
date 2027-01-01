"""Generate a masked S207 panel and score judgments committed before decoding."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from wassermark.meaning_text import Edit


def contexts(text, edit, width=200):
    a, b = edit.start, edit.end
    before = text[max(0, a - width) : a]
    after = text[b : b + width]
    if a > width and " " in before:
        before = "…" + before.split(" ", 1)[1]
    if b + width < len(text) and " " in after:
        after = after.rsplit(" ", 1)[0] + "…"
    return before, text[a:b], edit.text, after


def build(raw, seed=20780, limit=80):
    rng = random.Random(seed)
    options = defaultdict(list)
    for doc, row in enumerate(raw):
        for i, e in enumerate(row["extra"]):
            options[(doc, e["start"])].append(i)
    choices = [(doc, rng.choice(opts)) for (doc, _), opts in sorted(options.items())]
    panel = []
    key = []
    for idx, (doc, i) in enumerate(rng.sample(choices, min(len(choices), limit)), 1):
        row = raw[doc]
        e = Edit(**row["extra"][i])
        left, old, new, right = contexts(row["text"], e)
        dest = rng.choice(("A", "B"))
        a, b = (new, old) if dest == "A" else (old, new)
        panel.append(dict(id=idx, prefix=left, A=a, B=b, suffix=right))
        key.append(dict(doc=doc, choice=i, dest=dest, kind=e.kind))
    return panel, key


def encode(work):
    raw = json.loads((work / "control-private.json").read_text())
    panel, key = build(raw)
    path = work / "panel.jsonl"
    with path.open("x") as stream:
        for record in panel:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    with (work / "key.json").open("x") as stream:
        json.dump(key, stream)
    print(len(panel), "positions, SHA-256", sha256(path.read_bytes()).hexdigest())


def decode(work, judgments):
    path = work / "panel.jsonl"
    ratings = json.loads(judgments.read_text())
    key = json.loads((work / "key.json").read_text())
    results = json.loads((work / "control-results.json").read_text())
    assert ratings["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(key) == ratings["count"] == len(path.read_text().splitlines())
    flags = {f["id"]: f for f in ratings["flags"]}
    assert len(flags) == len(ratings["flags"]) and set(flags) <= set(range(1, len(key) + 1))
    seen = Counter()
    selected, selected_flags = set(), set()
    review = []
    for idx, ans in enumerate(key, 1):
        doc, opt = ans["doc"], ans["choice"]
        picked = opt in results["rows"][doc]["used"]
        if picked:
            selected.add(doc)
        seen["used"] += int(picked)
        if idx not in flags:
            continue
        flag = flags[idx]
        assert flag["side"] in ("A", "B", "both", "?")
        assert flag["severity"] in ("minor", "major", "uncertain")
        assert isinstance(flag["meaning"], bool)
        new = flag["side"] in (ans["dest"], "both", "?") or flag["meaning"]
        if new:
            seen["new"] += 1
            seen[flag["severity"]] += 1
            seen["meaning"] += int(flag["meaning"])
            seen["used_with_flag"] += int(picked)
            if picked:
                selected_flags.add(doc)
        else:
            seen["source_only"] += 1
        review.append(dict(id=idx, added=ans["dest"], picked=picked, kind=ans["kind"]))
    n = len(key)
    clean = n - seen["new"]
    result = dict(
        positions=n, clean=clean, clean_rate=clean / n if n else None,
        counts=dict(seen), articles_selected=len(selected),
        articles_with_selected_flag=len(selected_flags), flags=review,
        quality_gate=n >= 60 and clean / n >= .95 and not (seen["meaning"] or seen["major"]),
    )
    (work / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--judgments", type=Path)
    args = cli.parse_args()
    if args.judgments:
        decode(args.work, args.judgments)
    else:
        encode(args.work)
