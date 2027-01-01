"""Delivery with a certified extra deletion after the sentence-wise channel."""

from pathlib import Path
from wassermark.meaning_editor import sentences
import argparse
import json
from random import Random
from .outer import send, decode, admissible, LABELS
from research.landmark214.walks import next_parts
from research.landmark214.observation import table
from research.landmark214.check import draw
from research.mixtures212.probe import article, materialize
from research.mixtures212.algebra import parity


def trial(doc, F, guard):
    payload = draw(doc, 8)
    packet = send(doc, F, payload, guard=guard)
    if not packet:
        return None
    choices, reader = packet
    rng = Random(217000 + int(doc["id"]))
    valid = single = tested = merged = changes = 0
    for mask in [0, -1, rng.getrandbits(len(choices))]:
        s = materialize(doc, choices, mask)
        parts = next_parts(s)
        terms = [reader.start(t) for t in parts]
        total = parity(terms)
        assert decode(total, guard=guard) == payload
        for term in terms:
            assert admissible(term)
            assert decode(total ^ term, guard=guard) == payload
            single += int(term in LABELS)
            valid += 1
        # Independently reparse a rejoined string after a real deletion.
        j = rng.randrange(len(parts))
        t = " ".join(parts[:j] + parts[j + 1 :])
        merged += int(next_parts(t) != parts[:j] + parts[j + 1 :])
        for j, (start, frag) in enumerate(sentences(s)):
            t = s[:start] + s[start + len(frag) :]
            if next_parts(t) != parts[:j] + parts[j + 1 :]:
                changes += 1
                continue
            assert decode(reader.read(t), guard=guard) == payload
            tested += 1
    return dict(
        edits=sum(v.j > 0 for v in choices),
        choice=[v.j for v in choices],
        single=single,
        exposed=valid,
        reparsed=tested,
        merged=merged,
        changed_boundaries=changes,
    )


def run(root, archive, out, indices):
    result = []
    for i in indices:
        doc = article(root, i)
        F = table(
            [doc], [archive / f"{i // 5 * 5}.jsonl", archive / f"more{i}.jsonl"]
        ).__getitem__
        row = dict(index=i, id=doc["id"])
        for guard in (0, 8):
            row[f"g{guard}"] = trial(doc, F, guard)
        print(i, bool(row["g0"]), bool(row["g8"]), flush=True)
        result.append(row)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("indices", nargs="+", type=int)
    run(**vars(p.parse_args()))
