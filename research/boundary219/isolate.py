"""Post hoc diagnosis of isolated initials. Not part of the frozen S219 reader."""

import argparse
import json
from pathlib import Path
from random import Random
import re

from research.landmark214.audit.endpoints import check_pool
from research.landmark214.check import draw, exact
from research.landmark214.graph import Multi, local_boundary, separated
from research.landmark214.observation import table
from research.landmark214.walks import next_parts
from research.mixtures212.probe import Variant, article, materialize
from research.mixtures212.voices import entries
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import Edit, apply
from .routes import bounds, lines, shadow, shadow_doc, stable


INITIAL = re.compile(r"[А-ЯЁ]\.(?=\s|$)")


def split(line):
    """Peel initial-only prefixes after standard segmentation of the quote view."""
    view = shadow(line)
    for a, s in sentences(view):
        end = a + len(s)
        while INITIAL.match(view, a, end):
            yield line[a : a + 2]
            a += 2
            while a < end and line[a].isspace():
                a += 1
        if a < end:
            yield " ".join(line[a:end].split())


def read(text, F):
    reader = Multi(F, 9, "cycle")
    total = 0
    for line in lines(text):
        for s in split(line):
            v = reader.start(s)
            if v is None:
                return None
            total ^= v
    return total


def prepared(doc, F):
    check_pool(doc)
    view = shadow_doc(doc)
    rows = list(entries(doc))
    reader = Multi(F, 9, "cycle")
    groups = [[] for _ in rows]
    for a, b in bounds(doc):
        later = False
        for i in reversed(range(a, b)):
            vs, gap, last = rows[i]
            for j, v in enumerate(vs):
                mapped = view["rows"][i]["values"][j]
                # This same-length surrogate is only a writer-side proof device.
                for k in ("text", "after"):
                    if INITIAL.fullmatch(mapped[k]):
                        mapped[k] = "я."
                if all(
                    (not later or mapped[k].count('"') % 2 == 0)
                    and local_boundary(mapped[k], gap, last)
                    and list(split(v[k])) == next_parts(v[k])
                    for k in ("text", "after")
                ):
                    u, w = reader.read(v["text"]), reader.read(v["after"])
                    if u is not None and w is not None:
                        groups[i].append(Variant(j, u, u ^ w, v["cost"]))
            later |= any('"' in v[k] for v in vs for k in ("text", "after"))
    view["text"] = doc["text"][: doc["rows"][0]["start"]] + "".join(
        row["values"][0]["text"] + gap
        for row, (_, gap, _) in zip(view["rows"], rows, strict=True)
    )
    return view, groups


def sample(doc, F):
    view, groups = prepared(doc, F)
    data = dict(index=doc["index"], tests=[])
    for width in (8, 16):
        use = stable(view, groups, width)
        count, back = exact(use, width)
        for guard in [0] if width == 8 else [0, 8]:
            target = draw(doc, width - guard) << guard
            take = back(target)
            reachable = (
                count
                if not guard
                else sum(back(t << guard) is not None for t in range(256))
            )
            test = dict(
                width=width,
                guard=guard,
                target=target,
                reachable=reachable,
                present=take is not None,
            )
            data["tests"].append(test)
            if take is None:
                continue
            assert separated(view, take)
            selected = [
                vs[t.j] for (vs, _, _), t in zip(entries(doc), take, strict=True)
            ]
            edits = [Edit(**v["edit"]) for v in selected if v["edit"] is not None]
            clean = materialize(doc, take, 0)
            assert apply(doc["text"], edits) == clean
            assert [s for _, s in sentences(clean)] == [v["text"] for v in selected]
            assert all(F(" ".join(v["text"].split())) == v["after"] for v in selected)
            rng = Random(219000 + int(doc["id"]))
            for mask in [0, -1] + [rng.getrandbits(len(take)) for _ in range(8)]:
                text = materialize(doc, take, mask)
                expected = [
                    s
                    for i, v in enumerate(selected)
                    for s in next_parts(v["after" if mask >> i & 1 else "text"])
                ]
                assert [s for line in lines(text) for s in split(line)] == expected
                assert read(text, F) % (1 << width) == target
            test.update(edits=len(edits), choices=[v.j for v in take])
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "check", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = []
    for i in range(20):
        doc = article(args.dev if i < 10 else args.check, i)
        files = [args.archive / f"{i // 5 * 5}.jsonl", args.archive / f"more{i}.jsonl"]
        row = sample(doc, table([doc], files).__getitem__)
        data.append(row)
        print(i, [(t["reachable"], t["present"]) for t in row["tests"]], flush=True)
    args.out.write_text(json.dumps(data) + "\n")
