"""Reconstruct every equal S212 pair using S214's separate traceback solver."""

import argparse
import json
from pathlib import Path
from random import Random

from research.landmark214.check import exact
from research.mixtures212.probe import Variant, materialize
from research.mixtures212.voices import entries, value
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import Edit, apply


def replay(doc, record):
    assert doc["index"] == record["index"]
    target = Random(212000 + int(doc["id"])).getrandbits(8)
    parts = list(entries(doc))
    rows = []
    for vs, _, _ in parts:
        row = []
        for j, v in enumerate(vs):
            c = value(v["text"], "words") % 256
            f = value(v["after"], "words") % 256
            row.append(Variant(j, (c << 8) | f, c ^ f, int(j != 0)))
        rows.append(row)
    for protected in (False, True):
        use = [[v for v in g if not v.drift] or g for g in rows] if protected else rows
        count, back = exact(use, 16)
        assert count == 65536
        worst = 0
        for t in range(256):
            selected = back((t << 8) | t)
            items = [vs[v.j] for (vs, _, _), v in zip(parts, selected, strict=True)]
            edits = [Edit(**v["edit"]) for v in items if v["edit"] is not None]
            worst = max(worst, len(edits))
            if protected:
                assert sum(bool(v.drift) for v in selected) == record["misses"][0]
            elif t == target:
                assert len(edits) == record["target_edits"]
            clean = materialize(doc, selected, 0)
            assert clean == apply(doc["text"], edits)
            assert [s for _, s in sentences(clean)] == [v["text"] for v in items]
            assert value(clean, "words") % 256 == t
            assert value(materialize(doc, selected, -1), "words") % 256 == t
        if protected:
            assert worst <= record["worst_protected_edits"]
        else:
            assert worst == record["worst_equal_edits"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path, nargs="+")
    summary = Path(__file__).with_name("endpoints.jsonl")
    records = {r["index"]: r for r in map(json.loads, summary.read_text().splitlines())}
    for path in parser.parse_args().articles:
        doc = json.loads(path.read_bytes())
        replay(doc, records[doc["index"]])
        print(doc["index"], "512 checked", flush=True)
