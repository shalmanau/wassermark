"""Rejected S175 probe. Same-tree prepositional movement with attested boundaries."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from research.meaning_attested.documents import documents
from wassermark import meaning_substitute as sub
from wassermark.meaning_constructions import _frozen
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_flex import _scope_guard
from wassermark.meaning_linearize import _complex, _rel, _topology, _windows
from wassermark.meaning_native import _protected_blocks, _span_key
from wassermark.meaning_syntax import _TOKEN, _load, _same_tree, _spell

P = {
    "в",
    "во",
    "на",
    "к",
    "за",
    "у",
    "из",
    "до",
    "после",
    "при",
    "по",
    "с",
    "со",
    "от",
    "под",
    "перед",
    "о",
    "об",
}
FOCUS = set(
    "не ни даже только лишь почти именно уже ещё же ещё еще также бы как тоже когда где пока почему что зачем ни любой сам каждый первый второй кроме вместо соответственно".split()
)


def options(t, w):
    fan, spans = _topology(t)
    for h, row in _windows(t, fan, spans):
        if (
            t[h].pos != "VERB"
            or t[h].rel not in {"root", "ccomp", "advcl", "conj"}
            or not ("VerbForm=Fin" in t[h].feats or "Variant=Short" in t[h].feats)
        ):
            continue
        if any(
            t[k].rel in {"conj", "ccomp", "advcl", "xcomp", "parataxis"}
            or t[k].pos == "PART"
            or w[k] in FOCUS
            for k in fan[h]
        ):
            continue
        row = _complex(t, row)
        for j, d in enumerate(row):
            if (
                d.role != "obl"
                or d.size < 2
                or d.size > 6
                or w[d.start] not in P
                or t[d.start].head != d.root
                or t[d.start].rel != "case"
            ):
                continue
            if t[d.root].pos not in ("NOUN", "PROPN", "PRON"):
                continue
            if any(
                x.pos not in {"ADJ", "DET", "NOUN", "PROPN", "PRON", "ADP", "NUM"}
                for x in t[d.start : d.stop]
            ):
                continue
            for k in range(max(0, j - 2), min(len(row), j + 3)):
                if k == j:
                    continue
                focus = row[min(j, k) : max(j, k) + 1]
                if any(
                    v.role not in ("H", "obj", "iobj", "nsubj", "obl") for v in focus
                ):
                    continue
                if sum(v.role == "obl" for v in focus) > 1 and any(
                    v.role == "obl" and w[v.start] not in P for v in focus
                ):
                    continue
                a, b = focus[0].start, focus[-1].stop
                if b - a > 10 or any(
                    w[n] in FOCUS
                    or t[n].pos in {"PUNCT", "PART", "SCONJ", "CCONJ", "SYM", "X"}
                    or t[n].pos in ("VERB", "AUX")
                    and _rel(t[n]) not in {"aux", "cop"}
                    and n != h
                    for n in range(a, b)
                ):
                    continue
                if a and (
                    t[a - 1].pos in {"ADP", "SCONJ", "PART"} or w[a - 1] in FOCUS
                ):
                    continue
                if b < len(t) and t[b].pos in {"PART", "CCONJ", "SCONJ"}:
                    continue
                if not a and t[a].pos in ("NOUN", "ADJ", "ADV", "DET", "PROPN"):
                    continue
                idx = tuple(range(len(t)))
                q = d.stop if j < k else d.start
                before = idx[:a] + idx[q:b] + idx[a:q] + idx[b:]
                if not _scope_guard(t, before, "frame-swap", a, b):
                    continue
                if sum(x.pos == "ADP" for x in t[a:b]) > 2:
                    continue
                if any(
                    x.pos == "PROPN" and x.rel in {"nmod", "conj", "appos"}
                    for x in t[a:b]
                ):
                    continue
                role = "-".join(z.role for z in focus)
                yield a, b, q, before, role


def scores(t, w, o, bank):
    stats = []
    last = -1
    for j in o:
        if last + 1 != j:
            old_tgt = w[last + 1] if last + 1 < len(t) else "."
            start = w[last] if last >= 0 else "."
            stats.append((bank.bi(start, old_tgt), bank.bi(start, w[j]), w[j]))
        last = j
    return stats


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    models = root / "release"
    bank = sub._load(models)
    parser = _load("ru", (models / "parser").resolve())
    counts = Counter()
    rows = []
    for group, index, _, text, old in documents(root):
        blocked = _protected_blocks(text)
        known = {_span_key(text, e) for e in old}
        for off, s in sentences(text):
            spans = tuple(_TOKEN.finditer(s))
            if not 4 <= len(spans) <= 130:
                continue
            raw = tuple(k[0] for k in spans)
            lock = _frozen(raw)
            if lock is None or not (t := parser.parse(raw)):
                continue
            w = tuple(sub._norm(v) for v in raw)
            seen = set()
            for a, b, q, o, role in options(t, w):
                if o in seen or lock.intersection(range(a, b)):
                    continue
                seen.add(o)
                counts["raw"] += 1
                target = _spell(t, spans, o)
                e = local_edit(s, target, off, "order", 1.45)
                if (
                    not e
                    or any(blocked[e.start : e.end])
                    or _span_key(text, e) in known
                ):
                    continue
                counts["fresh"] += 1
                stats = scores(t, w, o, bank)
                if not any(n >= 2 for k, n, y in stats):
                    continue
                counts["attested"] += 1
                if not _same_tree(t, parser.parse(tuple(_TOKEN.findall(target))), o):
                    continue
                counts["matched"] += 1
                rows.append(
                    (
                        group,
                        index,
                        off,
                        a,
                        b,
                        q,
                        role,
                        stats,
                        s,
                        target,
                        text[e.start : e.end],
                        e.text,
                    )
                )
    Random(17501).shuffle(rows)
    (output / "pivots.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(counts, Counter(x[6] for x in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.root, args.output)
