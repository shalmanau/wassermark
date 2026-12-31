"""Measure incremental coverage and emit shuffled A/B windows for review.

Supply the S154 development root and an external output directory. Review
pairs.txt before consulting answers.json. No source text is stored in the tree.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
from statistics import median

from wassermark import meaning_attribution, meaning_native
from wassermark.meaning_bag import read
from wassermark.meaning_boundary import bound, columns
from wassermark.meaning_native import _span_key, prepare, write
from wassermark.meaning_sparse import Found
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import Edit, SEED, WIDTH, _Profile, _pieces, apply, words

SETS = (("gazeta", "news-a", 12), ("wiki-extra", "wiki-a", 18), ("dev", "v4", 9))


def inputs(root, review):
    for name, folder, n in SETS:
        with (root / f"{name}.jsonl").open(encoding="utf-8") as source:
            for line in islice(source, n * int(review), n * (1 + int(review))):
                row = json.loads(line)
                data = (root / folder / (str(row["id"]) + ".bank")).read_bytes()
                groups = json.loads(data)
                yield (
                    name,
                    row,
                    [Edit(**e) for group in groups.values() for e in group],
                    data,
                )


def independent(text, bank):
    """Maximum number of compatible edits before projection to the message."""
    choices, _ = columns(_Profile(_pieces(text), False, SEED), bank, WIDTH)
    count = end = 0
    for option in sorted(choices, key=lambda x: x.end):
        if option.start >= end:
            count += 1
            end = option.end
    return count


def trial(text, message, bank):
    packet = write(text, message, bank)
    if packet is None:
        return False, []
    assert apply(text, packet.edits) == packet.text
    for version in (
        packet.text,
        " ".join(packet.text.lower().replace("ё", "е").split()),
    ):
        result = read(version)
        if (
            not isinstance(result, Found)
            or result.message != message
            or result.tentative
        ):
            raise RuntimeError("The four-byte payload did not round-trip")
    return True, packet.edits


def measure(name, row, baseline, folder, verify):
    text = row["text"]
    with parse_session():
        added = meaning_attribution.edits(text, folder)
    old = prepare(text, baseline)
    new = prepare(text, baseline + added)
    existing = {_span_key(text, v) for v in old}
    changed = [v for v in new if _span_key(text, v) not in existing]
    single = [v for v in changed if v.kind.startswith("attribution-")]
    rec = dict(
        dataset=name,
        id=str(row["id"]),
        words=len(words(text)),
        raw=len(added),
        new=len(single),
        kinds=Counter(v.kind.removeprefix("attribution-") for v in single),
        combined=len(changed) - len(single),
        independent=independent(text, single),
        extra_independent=independent(text, new) - independent(text, old),
        old_bound=round(bound(text, old), 6),
        new_bound=round(bound(text, new), 6),
    )
    chosen = set()
    if verify:
        message = random.Random(154000 + int(row["id"])).randbytes(4).hex()
        rec["old_ok"], _ = trial(text, message, old)
        rec["new_ok"], selected = trial(text, message, new)
        chosen = {_span_key(text, v) for v in selected}
        rec["selected_new"] = sum(_span_key(text, v) in chosen for v in changed)
    pairs = []
    for v in changed:
        info = dict(
            dataset=name,
            id=rec["id"],
            start=v.start,
            kind=v.kind,
            selected=_span_key(text, v) in chosen,
        )
        pairs.append(
            (
                info,
                text[max(0, v.start - 170) : v.start],
                text[v.end : v.end + 170],
                text[v.start : v.end],
                v.text,
            )
        )
    return rec, pairs


def summarize(rows):
    out = {}
    for name, _, _ in SETS:
        group = [r for r in rows if r["dataset"] == name]
        delta = [r["new_bound"] - r["old_bound"] for r in group]
        totals = {
            k: sum(r[k] for r in group)
            for k in (
                "words",
                "raw",
                "new",
                "combined",
                "independent",
                "extra_independent",
                "old_bound",
                "new_bound",
                "old_ok",
                "new_ok",
                "selected_new",
            )
            if k in group[0]
        }
        out[name] = dict(
            **totals,
            articles=len(group),
            positive=sum(x > 1e-6 for x in delta),
            mean_gain_per_1000=round(1000 * sum(delta) / totals["words"], 4),
            median_gain=round(median(delta), 4),
            kinds=sum((r["kinds"] for r in group), Counter()),
        )
    return out


def evaluate(root, output, review, verify):
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (meaning_attribution, meaning_native)
    }
    rows, pairs = [], []
    digest = hashlib.sha256()
    for name, row, base, data in inputs(root, review):
        digest.update(row["text"].encode())
        digest.update(data)
        rec, extra = measure(name, row, base, root / "runtime", verify)
        rows.append(rec)
        pairs.extend(extra)
        print(f"{name} {len(rows)}", flush=True)
    metadata["inputs"] = digest.hexdigest()
    metadata["split"] = "review" if review else "development"
    metadata["verify"] = verify
    rng = random.Random(162031)
    rng.shuffle(pairs)
    answers = {}
    with (output / "pairs.txt").open("w", encoding="utf-8") as f:
        for i, (info, left, right, source, dest) in enumerate(pairs, 1):
            order = rng.randrange(2)
            a, b = (dest, source) if order else (source, dest)
            answers[i] = dict(info, edited="A" if order else "B")
            window = f"{i}. {left}⟦{a} | {b}⟧{right}"
            print(window.replace("\n", " ").replace("\r", " "), file=f)
    results = dict(metadata=metadata, summary=summarize(rows), articles=rows)
    for name, data in [("answers", answers), ("metrics", results)]:
        (output / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{len(answers)} pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--review", action="store_true")
    p.add_argument("--verify", action="store_true")
    evaluate(**vars(p.parse_args()))
