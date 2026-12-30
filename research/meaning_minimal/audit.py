"""Read-only replay of S133 and S106's deterministic typing and word checks."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from research.meaning_studio.frozen import check
from research.meaning_teacher.evaluate import variants
from wassermark.meaning_text import SEED

from .evaluate import HERE, _digest, _summary, verify
from .rank import Ranker
from .search import select


def run(work):
    results = json.loads((HERE / "metrics.json").read_text())
    inputs = json.loads((work / "test.json").read_text())
    counts = defaultdict(Counter)
    if len(inputs) != 12:
        raise ValueError("unexpected number of documents")
    for row, item in zip(inputs, results, strict=True):
        name, source = row["id"], row["text"]
        bankfile = work / "teacher" / (name + ".json")
        if (item["id"] != name or _digest(source.encode()) != row["sha256"]
                or _digest(bankfile.read_bytes()) != item["bank_sha256"]):
            raise ValueError("unexpected input")
        _, bank = variants(work, name, source)
        ranker = Ranker(source, bank)
        for mail, trial in zip(("h", "да"), item["trials"], strict=True):
            best, baseline, count = select(ranker, mail)
            if (trial["payload"] != mail or trial["candidates"] != count
                    or trial["chosen"] != _summary(best) or trial["reference"] != _summary(baseline)):
                raise ValueError("replay changed the rankings")
            if not best:
                continue
            path = work / "minimal" / f"{name}-{mail}.json"
            packet = verify(path, source, bank, mail, best.method)
            if packet != best.packet or _digest(path.read_bytes()) != trial["packet_sha256"]:
                raise ValueError("replay changed the published packet")
            for label, candidate in (("standard", baseline), ("minimal", best)):
                if not candidate:
                    continue
                rec = check(candidate.packet, mail, SEED, True)
                c = counts[mail, label, rec["mode"]]
                c["read"] += 1
                c.update(["retyped_" + rec["retyped"], "bare_" + rec["bare"]])
                c.update("position_" + v for v in rec["random_positions"])
                c.update({"inside_" + k: v for k, v in rec["edited_positions"].items()})
        print(name, "verified", flush=True)
    for key, totals in sorted(counts.items()):
        print(*key, dict(sorted(totals.items())))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
