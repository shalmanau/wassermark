"""Summarize paired parser outputs using one record per proposed edit."""
import argparse
import json
from pathlib import Path
import re

from .report import compare, group, subsets
from .review import decode, read, sample
from .train import dump


def labelled(folder, work, name):
    metadata = json.loads((folder/(name+".json")).read_bytes())
    rows = read(work/(name+".json"),folder/(name+".json"))
    grades = decode(rows,sample(rows),folder/(name+"_grades.json"))
    for i, row in enumerate(rows):
        row.update(grades[i])
    return rows, metadata


def pools(rows, words, names):
    result = dict(total=group(rows,words), groups=subsets(rows,lambda r:r["audit"]["moved"]))
    result["unshared"] = group([row for row in rows if len(row["votes"]) == 1], words)
    result["shared"] = group([row for row in rows if len(row["votes"]) == 2], words)
    result["no_changed_digits"] = group([
        r for r in rows if not re.search(r"\d",r["from"][r["start"]:r["end"]])],words)
    result["strict_parse"] = group([r for r in rows if set(r["votes"].values())-{"local"}],words)
    result["exact_parse"] = group([r for r in rows if "exact" in r["votes"].values()],words)
    result["initial"] = group([r for r in rows if r["audit"]["initial"]],words)
    result["narrow"] = group([r for r in rows if r["audit"]["initial"] and
                              set(r["votes"].values())-{"local"}],words)
    for name in names:
        subset = [r for r in rows if name in r["votes"]]
        result[name] = group(subset,words)
        result[name]["status"] = subsets(subset,lambda r:r["votes"][name])
    return result


def summarize(rows, metadata):
    summary = pools(rows,metadata["words"],metadata["inputs"])
    summary["families"] = {}
    for family in sorted({d["family"] for d in metadata["docs"]}):
        part = [r for r in rows if r["family"] == family]
        count = sum(d["words"] for d in metadata["docs"] if d["family"] == family)
        summary["families"][family] = pools(part,count,metadata["inputs"])
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("name")
    cli.add_argument("--baseline")
    opt = cli.parse_args()
    rows, meta = labelled(opt.folder,opt.work,opt.name)
    summary = summarize(rows,meta)
    if opt.baseline:
        path = opt.baseline+".json"
        earlier = read(opt.work/path,opt.folder/path)
        summary["vs_s90"] = compare(rows,earlier,meta["words"])
    print(summary["total"])
    dump(opt.folder/(opt.name+"_report.json"),summary)
