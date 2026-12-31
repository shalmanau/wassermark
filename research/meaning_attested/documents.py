"""Read only the four already-open S171 research samples."""

from __future__ import annotations

import json
from wassermark.meaning_text import Edit

SPLITS = (
    ("dev", "combine1710", 18),
    ("wiki-extra", "combine1711", 36),
    ("gazeta", "combine1712", 24),
    ("holdout", "auditFinal", 40),
)


def documents(root, check=False):
    for group, bank, size in SPLITS[-1:] if check else SPLITS[:3]:
        with (root / f"{group}.jsonl").open(encoding="utf-8") as file:
            for index, line in zip(range(1, size + 1), file, strict=True):
                item = json.loads(line)
                path = root / bank / (str(item["id"]) + ".bank")
                data = json.loads(path.read_text(encoding="utf-8"))
                old = [Edit(**row) for edits in data.values() for row in edits]
                yield group, index, item["id"], item["text"], old
