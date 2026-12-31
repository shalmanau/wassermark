"""Align article-level review windows to the source offsets for edit diagnostics."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from research.meaning_native.panels import aligned, emit, lines
from wassermark.meaning_text import Edit, apply

from .model import Document, Model


def records(folder, source, panels, arm="local"):
    assignment = json.loads((panels / "assignment.json").read_text())["key"]
    votes = defaultdict(list)
    for reviewer in ("one", "two"):
        for vote in json.loads((panels / reviewer / "review.json").read_text()):
            side = assignment[vote["case"]]
            if side["arm"] == arm:
                votes[side["id"]].append((side, vote))
    for row in lines(source):
        did = row["id"]
        if did not in votes:
            continue
        source_text = row["text"]
        rendered = (folder / (did + ".raw0.txt")).read_text()
        changes = json.loads((folder / (did + ".raw0.diff")).read_text())
        edits = [Edit(*(e[k] for k in ("start", "end", "text", "cost", "kind"))) for e in changes]
        assert apply(source_text, edits) == rendered
        issue = [0] * len(edits)
        tagged = [set() for _ in edits]
        original = list(re.finditer(r"\w+|[^\w\s]", source_text))
        written = list(re.finditer(r"\w+|[^\w\s]", rendered))
        projected = []
        delta = 0
        for e in edits:
            projected.append((e.start + delta, e.start + delta + len(e.text)))
            delta += len(e.text) - (e.end - e.start)
        for side, vote in votes[did]:
            out = side["output"].lower()
            a, b = (source_text, rendered) if out == "b" else (rendered, source_text)
            _, _, spans = aligned(a, b)
            assert len(spans) == side["groups"]
            for n, (i, p, j, q) in enumerate(spans, 1):
                if out == "a":
                    i, p, j, q = j, q, i, p
                u = original[i].start() if i < len(original) else len(source_text)
                v = original[p - 1].end() if p > i else u
                l = written[j].start() if j < len(written) else len(rendered)
                r = written[q - 1].end() if q > j else l
                touched = [
                    k
                    for k, e in enumerate(edits)
                    if (u < e.end and v > e.start) or (l < projected[k][1] and r > projected[k][0])
                ]
                if not touched and u == v:
                    touched = [
                        k
                        for k, e in enumerate(edits)
                        if e.end <= u and u - e.end <= 1 or e.start == u
                    ]
                severity = (
                    2
                    if n in vote["meaning"] + vote[out + "_major"]
                    else int(n in vote[out + "_minor"])
                )
                for k in touched:
                    issue[k] = max(issue[k], severity)
                    tagged[k].add((vote["case"], n))
                if severity and not touched:
                    raise ValueError(f"{did} group {n} has no edit")
        assert all(tagged), (did, tagged)
        yield did, source_text, edits, issue


def auc(positive, negative):
    if not positive or not negative:
        return None
    return sum((x > y) + 0.5 * (x == y) for x in positive for y in negative) / (
        len(positive) * len(negative)
    )


def grade(examples):
    out = {}
    for feature in ["length", "unigram", "original"]:
        for severity in (1, 2):
            pos = [e[feature] for e in examples if e["issue"] >= severity]
            neg = [e[feature] for e in examples if e["issue"] < severity]
            out[feature + str(severity)] = auc(pos, neg)
    return out


def evaluate(model, folder, source, panels, result):
    lm = Model(model)
    examples = []
    for did, text, bank, issue in records(folder, source, panels):
        doc = Document(text, lm)
        for e, label in zip(bank, issue, strict=True):
            diff, cond = doc.scores(e)
            examples.append(
                dict(
                    id=did,
                    start=e.start,
                    end=e.end,
                    kind=e.kind,
                    issue=label,
                    length=diff,
                    unigram=cond,
                    original=e.cost,
                )
            )
    scores = grade(examples)
    print(Counter(r["issue"] for r in examples), scores)
    emit(result, dict(metrics=scores, examples=examples))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("model", "folder", "source", "panels", "result"):
        p.add_argument(arg, type=Path)
    evaluate(**vars(p.parse_args()))
