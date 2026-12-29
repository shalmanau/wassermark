"""Post-hoc S41 diagnostic. Count visible names and cities before assembling rows."""
from collections import Counter
import json

from wassermark import event_extra as lex, event_text as base

from .study import HERE
from .tasks import TARGETS, cases
from .translit import normalize
from .translit_eval import archive, split


def visible(text):
    return set(base._mentions(base.normalize(text), lex.aliases()))


def audit(rows, outputs, lookup):
    result = {}
    for role, name in enumerate(("name", "city", "item")):
        counts = Counter()
        for row in rows:
            text = outputs[row["id"]]
            case = lookup[row["case"]]
            targets = {(role, r[role]) for r in case["original"] + case["new"]}
            before = {token for token in visible(text) if token[0] == role}
            after = {token for token in visible(normalize(text)) if token[0] == role}
            if row["marked"]:
                original = {(role, r[role]) for r in case["original"]}
                counts["marked"] += 1
                counts["marked_all_original_present"] += int(original <= after)
                counts["marked_all_four_present"] += int(targets <= after)
            counts["expected"] += len(targets)
            counts["old_found"] += len(before & targets)
            counts["new_found"] += len(after & targets)
            counts["new_unexpected"] += len((after - before) - targets)
            counts["lost"] += len((before - after) & targets)
        result[name] = counts
    return result


if __name__ == "__main__":
    outputs, _ = archive()
    lookup = {r["i"]: r for r in cases()}
    rows = json.loads((HERE/"translit_results.json").read_bytes())["records"]
    report = {}
    for tag, data in split(rows).items():
        report[tag] = {t: audit([r for r in data if r["target"] == t], outputs, lookup)
                       for t in TARGETS}
    (HERE/"translit_roles.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["main"])
