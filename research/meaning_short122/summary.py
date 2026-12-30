"""Audit the candidate labels, frozen editor runs and distinct decoded outputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from wassermark.meaning_protocol import read as decode
from wassermark.meaning_text import Edit, apply
from .context import INPUTS
from .data import documents, dump
from .measure import HERE, judged, read


def check(work, inputs, repeat):
    labels = read(HERE / "packet_grades.json")
    docs = {d.name: d for d in documents(inputs)}
    packets = read(work / "packets.json") | read(work / "preferred.json")
    if len(labels) != len(packets):
        raise ValueError("Missing or repeated output")
    for digest, row in packets.items():
        text = row["text"]
        edits = [Edit(**e) for e in row["edits"]]
        source = docs[row["doc"]].text
        assert text == apply(source, edits)
        assert sha256(text.encode()).hexdigest() == digest and digest[:8] in labels
        assert text.count("\n") == source.count("\n")
        assert not any(e.kind.endswith(("-year-case", "-year-full")) for e in edits)
        found = decode(text)
        assert found.message == row["message"] and not found.corrected
    results = {}
    for key in ["roundtrip", "package"]:
        for row in read(work / (key+".json"))["docs"]:
            hist = results.setdefault(row.get("mode", "package"), {"good": 0, "total": 0, "strong_good": 0})
            for hit in row["results"]:
                ok = labels[hit["digest"][:8]][0] == 7
                hist["good"] += ok
                hist["strong_good"] += ok and not hit["tentative"]
                hist["total"] += 1
    transfer = {d.name:d for d in documents([repeat])}
    raw = judged(work / "repeat.json", HERE / "repeat_grades.json", transfer)
    all_rows = [r for rows in raw.values() for r in rows]
    parallel = [r for r in all_rows if r["stable"] and r["parallel"] and not r["competitive"]]
    def counts(rows):
        return dict(n=len(rows), risks=sum(r["grade"] < 4 for r in rows),
                    accepted=sum(r["grade"] == 7 for r in rows),
                    grammar_errors=sum(not r["grade"] & 2 for r in rows))
    combined = read(work / "full_style.json")
    details = {}
    refs = dict(combined["sha256"])
    refs["repeat.json"] = sha256((work / "repeat.json").read_bytes()).hexdigest()
    for filename, digest in refs.items():
        if sha256((work / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Candidate or editor run changed")
    for name, modes in combined["results"].items():
        details[name] = {m: {k: v["total"][k] for k in ("candidates", "risks", "grammar", "natural",
                                                         "approved", "locked", "new", "gain")}
                         for m, v in modes.items()}
    for series, (name, grade) in INPUTS.items():
        judged(work / name, HERE / grade, docs)
    return dict(sha256=refs, raw_before_repair_exclusion=details,
                replication=dict(words=sum(d.words for d in transfer.values()), raw=counts(all_rows),
                                 parallel=counts(parallel)), output_quality=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("repeat", type=Path)
    cli.add_argument("inputs", nargs="+", type=Path)
    opt = cli.parse_args()
    dump(opt.report, check(opt.work, opt.inputs, opt.repeat))
