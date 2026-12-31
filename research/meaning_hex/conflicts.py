"""Repeat the missed reads from checks.json. Do not retain false payloads."""

from collections import Counter
import json
from pathlib import Path
import sys

from wassermark.meaning_bag import read
from wassermark.meaning_protocol import Conflict
from wassermark.meaning_text import words

from .channel import Hex
from .checks import corrupt
from .measure import OLD_PROTECTED, classify
from .rank import HERE, inputs, digest
from .search import RetryH1


def inspect(reader, text, msg, index):
    flat = list(words(text))
    corrupt(flat, index)
    damaged = " ".join(flat)
    old = read(damaged)
    method = "conflict" if isinstance(old, Conflict) else old.method if old else "absent"
    extra = reader.read(damaged)
    status = classify(reader.combined(damaged), msg)
    return dict(index=index, previous=method, previous_status=classify(old, msg),
                h1_exact=bool(extra and extra.message == msg), combined=status)


def run(work):
    banks = inputs(work)
    main = json.loads((HERE / "result.json").read_bytes())
    indexed = {(r["id"], r["message"]): r for r in main["trials"]}
    checks = json.loads((HERE / "checks.json").read_bytes())
    writer, reader = Hex(127), Hex(127)
    failures = []
    for row in checks["positions"]["rows"]:
        if not row["failed"]:
            continue
        name, msg = row["id"], row["message"]
        packet = writer.guarded_write(banks[name], msg)
        assert indexed[name, msg]["sha256"] == digest(packet.text)
        for index in row["failed"]:
            info = inspect(reader, packet.text, msg, index)
            assert not info["h1_exact"] or info["combined"] != "exact"
            failures.append(dict(id=name, message=msg, **info))
    alt = json.loads((HERE / "search_248.json").read_bytes())
    writer, reader = RetryH1(248), Hex(248)
    added = []
    for row in alt["H1"]["rows"]:
        if row["old"] in OLD_PROTECTED or not row["written"]:
            continue
        name, msg = row["id"], row["message"]
        packet = writer.guarded_write(banks[name], msg)
        assert digest(packet.text) == row["sha256"]
        statuses, failed = Counter(), []
        size = len(words(packet.text))
        for index in range(size):
            flat = list(words(packet.text))
            corrupt(flat, index)
            damaged = " ".join(flat)
            extra = reader.read(damaged)
            status = classify(reader.combined(damaged), msg)
            statuses[status] += 1
            if not extra or extra.message != msg or status != "exact":
                failed.append(inspect(reader, packet.text, msg, index))
        added.append(dict(id=name, message=msg, positions=size, combined=dict(statuses), failed=failed))
    return dict(primary_conflicts=failures, extra_248=added)


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    print(result, flush=True)
    (HERE / "conflicts.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
