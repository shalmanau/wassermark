"""Review bookkeeping and exact use of rated edits in earlier four-byte outputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import argparse
import re

from wassermark.meaning_expand import _proposals
from wassermark.meaning_native import checked_write
from wassermark.meaning_syntax import parse_session
from wassermark.meaning_text import Edit
from research.meaning_native.experiment import trials
from .baselines import dataset
from .eval import joined
from .attacks import status


def review(folder, label_file):
    blind = (folder / "blind.jsonl").read_bytes()
    lines = blind.decode().splitlines()
    labels = json.loads(label_file.read_text())
    assert labels["panel_sha256"] == sha256(blind).hexdigest()
    keys = list(map(json.loads, (folder / "key.jsonl").read_text().splitlines()))
    reviewer = labels["independent_agent"]
    assert reviewer["through"] == len(lines) == len(keys)
    records = []
    for i, (line, key) in enumerate(zip(lines, keys), 1):
        assert key["sha"] == sha256(line.encode()).hexdigest()
        pair = json.loads(line)
        assert pair["id"] == key["id"] == f"P{i:03}"
        new = key["new"]
        replacement = re.findall("‹([^›]*)›", pair[new])
        assert len(replacement) == 1
        records.append(
            dict(
                number=i,
                doc=key["doc"],
                kind=key["kind"],
                start=key["start"],
                end=key["end"],
                text=replacement[0],
                new_defect=i in reviewer[new],
                old_defect=i in reviewer["A" if new == "B" else "B"],
                meaning=i in reviewer["meaning"],
                uncertain=i in reviewer["uncertain"],
                citation=i in labels.get("quotation_audit", []),
            )
        )
    return records


def aggregate(records):
    sizes = Counter(r["kind"] for r in records)
    issues = Counter(r["kind"] for r in records if r["new_defect"])
    return dict(
        n=len(records),
        documents=len({r["doc"] for r in records}),
        issues=issues,
        sizes=sizes,
        **{
            k: sum(r[k] for r in records)
            for k in ("new_defect", "old_defect", "meaning", "uncertain", "citation")
        },
    )


def run(folder, data, root, out, independent=False):
    if independent:
        data, groups, labels = root, ("holdout",), "labels2.json"
        annotation, bank_dir, trials_dir = "review2", "holdout-base", "reserve"
    else:
        groups, labels = ("wiki-extra", "gazeta"), "labels.json"
        annotation, bank_dir, trials_dir = "review", "base", "attacks"
    records = review(root / annotation, Path(__file__).with_name(labels))
    table = aggregate(records)
    selected = defaultdict(list)
    for r in records:
        selected[r["doc"]].append(r)
    attempts = []
    for group in groups:
        prior = {
            (x["id"], x["trial"]): x["new"]["clean"]
            for x in map(json.loads, (root / trials_dir / (group + ".jsonl")).read_text().splitlines())
        }
        for doc, source in dataset(data / (group + ".jsonl")):
            if doc not in selected:
                continue
            base = json.loads((root / bank_dir / (doc + ".json")).read_text())
            initial = [Edit(**e) for v in base["pools"].values() for e in v]
            with parse_session():
                bank = joined(source, initial + _proposals(source, folder, strict=independent))
            for i, (_, m) in enumerate(trials(doc)):
                if i >= 3:
                    break
                p = checked_write(source, m, bank)
                st = status(p.text, m) if p and p.edits else "refused"
                assert st == prior[doc, i]
                if st != "ok":
                    continue
                direct = []
                possible = []
                for r in selected[doc]:
                    if any(
                        (e.start, e.end, e.text) == (r["start"], r["end"], r["text"]) for e in p.edits
                    ):
                        direct.append(r["number"])
                    elif any(
                        e.kind in ("inside", "adjacent")
                        and e.start <= r["start"] < r["end"] <= e.end
                        and r["text"] in e.text
                        for e in p.edits
                    ):
                        possible.append(r["number"])
                attempts.append(dict(direct=direct, possible=possible))
            print(group, doc, len(attempts), flush=True)
    table["attempts"] = len(attempts)
    index = {r["number"]: r for r in records}
    table["used"] = {}
    for mode in ("direct", "possible"):
        counts = Counter(i for row in attempts for i in row[mode])
        table["used"][mode] = dict(
            uses=sum(counts.values()),
            unique=len(counts),
            defects=sum(n for i, n in counts.items() if index[i]["new_defect"]),
            outputs_with_defect=sum(any(index[i]["new_defect"] for i in row[mode]) for row in attempts),
            outputs_with_semantic_issue=sum(
                any(index[i]["meaning"] for i in row[mode]) for row in attempts
            ),
            outputs_with_citation=sum(any(index[i]["citation"] for i in row[mode]) for row in attempts),
            by_pair=counts,
        )
    out.write_text(json.dumps(table, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "data", "root", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--independent", action="store_true")
    run(**vars(parser.parse_args()))
