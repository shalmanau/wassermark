"""Re-run the joint writer after excluding two upstream edit families."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from research.meaning_subject.bench import PROFILE, Review, save, trial
from wassermark.meaning_text import Edit, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = json.loads(Path(__file__).with_name("primary.json").read_text())
    review = Review()
    results = []
    for doc in base["rows"]:
        label = doc["id"]
        if label not in PROFILE:
            continue
        row = json.loads((args.folder/"edits"/(label+".json")).read_text())
        text = row["text"]
        assert sha256(text.encode()).hexdigest() == doc["text_sha256"]
        before = tuple(Edit(**r) for r in row["combined"])
        edits = tuple(e for e in before if e.kind not in ("permute-local", "construction-passive"))
        stats = {"id": label, "excluded": [i for i, e in enumerate(before) if e not in edits]}
        for mode, bank in (("bank", edits[:-doc["count"]]), ("joint", edits)):
            attempts = trial(label, "bank", text, bank, review)
            stats[mode] = dict(bits=round(estimate(text, bank), 4), writes=attempts)
            print(label, mode, stats[mode]["bits"], [e["message"] for e in attempts])
        results.append(stats)
    save(args.output, results)


if __name__ == "__main__":
    main()
