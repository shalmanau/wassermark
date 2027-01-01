"""Use only existing S212 and S214 edges. A missing edge is a hard error."""

import argparse
import json
from pathlib import Path
from random import Random

from research.landmark214.check import draw, exact
from research.landmark214.graph import Multi, available, local_boundary
from research.landmark214.observation import table
from research.mixtures212.probe import article, materialize
from research.mixtures212.voices import entries
from research.landmark214.audit.endpoints import check_pool
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import Edit, apply
from .routes import (
    INF,
    bounds,
    certify,
    compatible,
    lines,
    read,
    shadow_doc,
    solve,
    stable,
)


def failures(doc, groups, usable, width):
    problems = []
    loc = {j: i for i, (a, b) in enumerate(bounds(doc)) for j in range(a, b)}
    for j, ((vs, gap, last), group, keep) in enumerate(
        zip(entries(doc), groups, usable, strict=True)
    ):
        if keep:
            continue
        if not any(
            all(local_boundary(v[k], gap, last) for k in ("text", "after")) for v in vs
        ):
            kind = "local"
        elif not group:
            kind = "unresolved"
        elif all(v.drift % (1 << width) for v in group):
            kind = "drift"
        else:
            kind = "delimiter"
        problems.append(dict(row=j, line=loc[j], cause=kind))
    return problems


def check(doc, F, result, width, guard):
    target = draw(doc, width - guard) << guard
    proposal = result.back(target)
    stats = dict(
        guard=guard,
        target=target,
        reachable=int((result.costs[:: 1 << guard] < INF).sum()),
        present=proposal is not None,
    )
    if proposal is None:
        return stats
    selected, skipped = proposal
    assert certify(doc, selected, skipped)
    items = [vs[v.j] for (vs, _, _), v in zip(entries(doc), selected, strict=True)]
    edits = [Edit(**v["edit"]) for v in items if v["edit"] is not None]
    outgoing = materialize(doc, selected, 0)
    assert outgoing == apply(doc["text"], edits)
    assert [s for _, s in sentences(outgoing)] == [v["text"] for v in items]
    assert all(F(" ".join(v["text"].split())) == v["after"] for v in items)
    rng = Random(219000 + int(doc["id"]))
    calls = []
    for mask in [0, -1] + [rng.getrandbits(len(items)) for _ in range(8)]:
        message, path, count = read(materialize(doc, selected, mask), F, width)
        assert message == target and path == skipped
        calls.append(count)
    return dict(
        **stats,
        edits=len(edits),
        skipped=skipped,
        calls=calls,
        choices=[v.j for v in selected],
    )


def inspect(doc, F):
    check_pool(doc)
    touched = {
        " ".join(v["text"].split()) for row in doc["rows"] for v in row["values"]
    }

    def counted(s):
        touched.add(s)
        return F(s)

    groups = available(doc, Multi(counted, 9, "cycle"))
    viewed = shadow_doc(doc)
    ready = compatible(doc, viewed, groups)
    ranges = list(bounds(doc))
    assert len(ranges) == len(lines(doc["text"]))
    row = dict(index=doc["index"], lines=len(ranges), calls=len(touched), widths={})
    for b in (8, 16):
        baseline = stable(doc, groups, b)
        protected = stable(viewed, ready, b + 4)
        errors = failures(doc, ready, protected, b + 4)
        for f in errors:
            if groups[f["row"]] and not ready[f["row"]]:
                f["cause"] = "shadow"
        result = solve(protected, ranges, b)
        tests = [check(doc, F, result, b, 0)]
        if b == 16:
            tests.append(check(doc, F, result, b, 8))
        del result
        # An alternative protocol with a separate list of erased line indices.
        omit = sorted({f["line"] for f in failures(doc, groups, baseline, b)})
        keep = [
            g for i, (a, z) in enumerate(ranges) if i not in omit for g in baseline[a:z]
        ]
        count, _ = exact(keep, b)
        row["widths"][b] = dict(
            blocked=errors, tests=tests, side_info=omit, informed=count
        )
    return row


def run(root, archive, out, start):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    data = []
    for i in range(start, start + 10):
        doc = article(root, i)
        F = table(
            [doc], [archive / f"{i // 5 * 5}.jsonl", archive / f"more{i}.jsonl"]
        ).__getitem__
        info = inspect(doc, F)
        print(
            i,
            info["widths"][16]["blocked"],
            *[
                (q["reachable"], q["present"])
                for v in info["widths"].values()
                for q in v["tests"]
            ],
            info["widths"][16]["informed"],
            flush=True,
        )
        data.append(info)
    out.write_text(json.dumps(data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--start", type=int, choices=(0, 10), default=0)
    run(**vars(p.parse_args()))
