"""Measure density, precision, coverage and marginal changes beyond S90."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from research.meaning_constructions.review import shape
from .review import decode, read, sample
from .train import dump


def valid(row):
    return row["meaning"] and row["grammar"] and row["natural"]


def auc(rows, key, label):
    positives = [key(r) for r in rows if label(r)]
    negatives = [key(r) for r in rows if not label(r)]
    if not positives or not negatives:
        return None
    return round(sum((p > n)+.5*(p == n) for p in positives for n in negatives)
                 / (len(positives) * len(negatives)), 4)


def group(rows, words=None):
    out = shape(rows)
    out.update(meaning_risk=sum(not r["meaning"] for r in rows),
               grammar_risk=sum(not r["grammar"] for r in rows),
               style_risk=sum(not r["natural"] for r in rows))
    chosen = [r for r in rows if valid(r)]
    out["reviewed"] = shape(chosen)
    out["precision"] = round(len(chosen)/len(rows), 4) if rows else None
    docs = {r["doc"] for r in rows}
    bad = {r["doc"] for r in rows if not valid(r)}
    out.update(docs=len(docs), clean_docs=len(docs-bad))
    if words:
        out["words"] = words
        out["good_per_100"] = round(100*len(chosen)/words, 4)
    return out


def subsets(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: group(v) for k,v in sorted(groups.items())}


def compare(rows, earlier, words):
    ids = {e["id"]: e for e in earlier}
    new = [r for r in rows if r["id"] not in ids]
    known = [r for r in rows if r["id"] in ids]
    if any((r["from"], r["to"]) != (ids[r["id"]]["from"], ids[r["id"]]["to"]) for r in known):
        raise ValueError("Mismatched reference pair")
    before = shape(earlier)
    after = shape(earlier+[r for r in new if valid(r)])
    gains = {key: round(after[key]-v, 4) for key,v in before.items()}
    return dict(reference=before, overlap=group(known, words), extra=group(new, words),
                changes_over_reference=gains)


def report(rows, pilot, earlier, scores, grades):
    for i, row in enumerate(rows):
        row.update(grades[i])
        reverse, direct = scores[row["id"]]
        row["direction"] = direct-reverse
    words = pilot["words"]
    docs = {d["id"]: d for d in pilot["docs"]}
    out = dict(total=group(rows, words),
               per_doc={name:group([r for r in rows if r["doc"] == name], d["words"])
                        for name,d in docs.items()},
               per_family={}, comparison=compare(rows, earlier, words))
    for family in sorted({d["family"] for d in docs.values()}):
        part = [r for r in rows if r["family"] == family]
        count = sum(d["words"] for d in docs.values() if d["family"] == family)
        out["per_family"][family] = dict(total=group(part, count),
                                         comparison=compare(part,[r for r in earlier if r["family"] == family],count))
    out["no_changed_digits"] = group([r for r in rows if not re.search(
        r"\d",r["from"][r["start"]:r["end"]])], words)
    out["kinds"] = subsets(rows, lambda r:r["kind"])
    out["roles"] = subsets(rows, lambda r:r["audit"]["moved"])
    out["heads"] = subsets(rows, lambda r:r["audit"]["head"])
    out["auroc"] = {}
    out["top"] = {}
    for key in ("cost","probability","logit","context","length","direction"):
        def rank(r):
            score = r[key] if key in ("cost","direction") else r["audit"][key]
            return -score if key in ("cost","length") else score

        out["auroc"][key] = dict(all=auc(rows, rank, valid))
        for label in ("meaning","grammar","natural"):
            out["auroc"][key][label] = auc(rows, rank, lambda r:r[label])
        ordered = sorted(rows, key=rank, reverse=True)
        if key in ("cost", "direction"):
            out["top"][key] = {str(n):group(ordered[:n], words) for n in (20, 50, 100) if len(rows) >= n}
    out["thresholds"] = {}
    for threshold in (-2.5, 0):
        chosen = [r for r in rows if r["direction"] >= threshold]
        out["thresholds"][str(threshold)] = dict(total=group(chosen,words),
                                               comparison=compare(chosen,earlier,words))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pairs", "baseline", "baseline_pairs", "grades", "scores", "output"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    rows = read(opt.pairs, opt.pilot)
    earlier = read(opt.baseline_pairs, opt.baseline)
    pilot = json.loads(opt.pilot.read_bytes())
    baseline = json.loads(opt.baseline.read_bytes())
    def corpus(data):
        return [(d["id"], d["family"], d["sentences"], d["words"]) for d in data["docs"]]

    if corpus(pilot) != corpus(baseline):
        raise ValueError("Different baseline source")
    result = report(rows, pilot, earlier, json.loads(opt.scores.read_bytes()),
                    decode(rows, sample(rows), opt.grades))
    dump(opt.output,result)
    print(result["total"],result["comparison"],result["auroc"],sep="\n")
    for threshold,data in result["thresholds"].items():
        print(threshold,data["total"])
