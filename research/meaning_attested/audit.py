"""Paired ablation of S175 against the frozen S171 banks and encoder."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import process_time

from research.meaning_attested.documents import SPLITS, documents
from research.meaning_dense.audit import check, choose, sentence
from research.meaning_native.experiment import Receiver, trials
from wassermark import meaning_attested as attested, meaning_native as native
from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import sentences
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import apply, words


def source(text, models):
    with parse_session():
        start = process_time()
        added = attested.edits(text, models)
        second = process_time()
        shared = attested.edits(text, models)
        stop = process_time()
    if added != shared:
        raise ValueError("Shared analysis changed the options")
    return added, second - start, stop - second


def combined(text, edit, chosen):
    for off, s in sentences(text):
        end = off + len(s)
        if off <= edit.start and edit.end <= end:
            within = [e for e in chosen if off <= e.start and e.end <= end]
            after = apply(text, within)[
                off : end + sum(len(e.text) - (e.end - e.start) for e in within)
            ]
            return sentence(text, edit) + "\n    " + after
    raise ValueError("No matching sentence")


def review(rows, title, output, grades):
    items = list(rows)
    Random(17501).shuffle(items)
    sheet = "".join(f"{n:04d} {s}\n" for n, (*_, s) in enumerate(items))
    key = "".join(
        f"{n:04d}\t{d}\t{i}\t{k}\t{p}\n" for n, (d, i, k, p, _) in enumerate(items)
    )
    digest = sha256(sheet.encode()).hexdigest()
    (output / (title + ".txt")).write_text(sheet, encoding="utf-8")
    (output / (title + ".key")).write_text(key, encoding="utf-8")
    print(title, len(items), digest, Counter(x[2] for x in items))
    if grades:
        check(grades / (title + ".tsv"), digest, len(items))


def attempt(text, msg, bank, receiver):
    packet = native.write(text, msg, bank)
    if not packet:
        return None
    if apply(text, packet.edits) != packet.text:
        raise ValueError("Non-reproducible edit list")
    result = receiver.verify(packet.text, msg)
    if any(
        not result[key]["exact"] or result[key]["wrong"] for key in ("copy", "retyped")
    ):
        raise ValueError("Recovery failure")
    return packet


def run(root, output, reserved, grades):
    output.mkdir(exist_ok=True, parents=True)
    stats = []
    contexts = []
    actual = []
    timings = []
    receiver = Receiver()
    try:
        for group, index, did, text, old in documents(root, reserved):
            fresh, cold, warm = source(text, root / "release")
            timings.append((cold, warm))
            base = native.prepare(text, old)
            merged = native.prepare(text, old + fresh)
            known = {native._span_key(text, e) for e in base}
            novel = [e for e in merged if native._span_key(text, e) not in known]
            direct = [e for e in novel if e.kind.startswith("attested-")]
            for e in novel:
                contexts.append((group, index, e.kind, e.start, sentence(text, e)))
            before = bound(text, base)
            sites = len(choose(base))
            _, msg = next(trials(did))
            packet = attempt(text, msg, base, receiver)
            marked = attempt(text, msg, merged, receiver) if merged != base else packet
            picked = [e for e in marked.edits if e in novel] if marked else []
            for e in picked:
                actual.append(
                    (group, index, e.kind, e.start, combined(text, e, marked.edits))
                )
            row = dict(
                group=group,
                index=index,
                words=len(words(text)),
                raw=len(fresh),
                new=len(direct),
                combined=len(novel) - len(direct),
                sites=sites,
                gain=len(choose(merged)) - sites,
                old_bound=round(before, 5),
                gain_bound=round(bound(text, merged) - before, 5),
                base=len(packet.edits) if packet else 0,
                plus=len(marked.edits) if marked else 0,
                selected=len(picked),
            )
            stats.append(row)
            print(
                group,
                index,
                row["new"],
                row["gain"],
                row["base"],
                row["plus"],
                flush=True,
            )
    finally:
        receiver.close()
    phase = "check" if reserved else "tuning"
    review(contexts, phase, output, grades)
    review(actual, phase + "-chosen", output, grades)
    with (output / (phase + "-results.tsv")).open(
        "w", encoding="utf-8", newline=""
    ) as file:
        table = csv.DictWriter(
            file, delimiter="\t", fieldnames=list(stats[0]), lineterminator="\n"
        )
        table.writeheader()
        table.writerows(stats)
    for group in [r[0] for r in SPLITS] + ["all"]:
        pool = [r for r in stats if group in (r["group"], "all")]
        if not pool:
            continue
        totals = {k: round(sum(r[k] for r in pool), 4) for k in list(stats[0])[2:]}
        print(group, totals)
        print(
            "paired",
            Counter((bool(r["base"]), bool(r["plus"])) for r in pool),
            "used",
            sum(bool(r["selected"]) for r in pool),
            "affected",
            sum(bool(r["gain"]) for r in pool),
            "gain on failures",
            sum(r["gain"] for r in pool if not r["base"]),
        )
    print(
        "median CPU, ms", *(round(1000 * median(times), 2) for times in zip(*timings))
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--grades", type=Path)
    args = cli.parse_args()
    run(args.root, args.output, args.check, args.grades)
