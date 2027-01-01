"""Reproduce the exact toy calculation and the predeclared article illustration."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from wassermark.meaning_text import Edit, _pieces, apply
from .poly import PRIMES, exhaustive, read, residues, witnesses

HERE = Path(__file__).resolve().parent
ARTICLE = HERE.parent / "meaning_original191" / "input.txt"


def prepare(text, folder):
    from wassermark.meaning_editor import Editor
    from wassermark.meaning_native import propose, prepare, safe_bank

    groups = propose(Editor(folder, threads=1), text)
    return [asdict(e) for e in safe_bank(text, prepare(text, (
        e for g in groups.values() for e in g
    )))]


def spans(p):
    for group in range(p.n):
        ids = [i for i, k in enumerate(p.groups) if k == group]
        yield ids[0], ids[-1]


def prefix(text, limit):
    p = _pieces(text)
    first_after = next((a for a, b in spans(p) if b >= limit), None)
    return text if first_after is None else text[: p.starts[first_after]].rstrip()


def stress(out, message):
    p = _pieces(out)
    counts = {name: dict(correct=0, wrong=0, none=0) for name in ("word", "group", "delete")}
    for a, b in spans(p):
        for mode, i, j, v in (
            ("word", (a + b) // 2, (a + b) // 2, "проверка"),
            ("group", a, b, "проверка"),
            ("delete", a, b, ""),
        ):
            changed = out[: p.starts[i]] + v + out[p.ends[j] :]
            assert changed != out
            assert _pieces(changed).n == p.n - (mode == "delete")
            got = read(changed)
            counts[mode]["correct" if got == message else "none" if got is None else "wrong"] += 1
    assert counts["word"]["correct"] == counts["group"]["correct"] == p.n
    return counts


def article(text, bank):
    summary = {}
    demo = None
    for limit in (250, 500, 750, 1000):
        s = prefix(text, limit)
        p = _pieces(s)
        allowed = [e for e in bank if e.end <= len(s)]
        row = dict(words=len(p.tokens), groups=p.n, options=len(allowed),
                   clean_read=read(s), clean_residues=residues(s, 3), coverage={})
        for q in PRIMES:
            paths, certificate = witnesses(s, allowed, q)
            row["coverage"][q] = dict(exact=[len(d) for d in paths], strength=list(certificate))
            if q != 3 or demo is not None or not all(len(d) == q for d in paths):
                continue
            demo = dict(limit=limit, messages={})
            for m in range(3):
                edits = [e for d in paths for e in d[m].edits]
                out = apply(s, edits)
                demo["messages"][m] = dict(
                    edits=[dict(at=e.start, old=s[e.start:e.end], new=e.text) for e in edits],
                    digest=sha256(out.encode()).hexdigest(),
                    words=len(_pieces(out).tokens),
                    mutations=stress(out, m),
                )
        summary[limit] = row
    return dict(prefixes=summary, demo=demo)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, help="Verify original edit bank using the native editor")
    cli.add_argument("--check", action="store_true", help="Require an exact match to result.json")
    args = cli.parse_args()
    text = ARTICLE.read_text(encoding="utf-8")
    src = json.loads((HERE / "edits.json").read_text(encoding="utf-8"))
    assert src["input_digest"] == sha256(text.encode()).hexdigest()
    if args.models:
        assert prepare(text, args.models) == src["edits"]
    result = dict(finite=exhaustive(), **article(text, [Edit(**e) for e in src["edits"]]))
    data = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        assert data == (HERE / "result.json").read_text(encoding="utf-8")
        print("OK")
    else:
        print(data, end="")


if __name__ == "__main__":
    run()
