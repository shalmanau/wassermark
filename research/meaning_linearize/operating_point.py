"""Break down the previously specified ruT5 screen by source, parser and S90 overlap."""
import argparse
import json
from pathlib import Path
import re

from .paired import labelled
from .report import compare, group
from .review import read
from .train import dump


def point(rows,words,tags,reference):
    included = [r for r in rows if r["direction"] >= -2.5]
    summary = {}
    for key,subset in [("all",included), *((tag,[r for r in included if tag in r["votes"]]) for tag in tags)]:
        summary[key] = dict(total=group(subset,words),
                            no_changed_digits=group([r for r in subset if not re.search(
                                r"\d",r["from"][r["start"]:r["end"]])],words))
        if reference is not None:
            summary[key]["vs_s90"] = compare(subset,reference,words)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("name")
    cli.add_argument("--prior", nargs="+")
    cli.add_argument("--baseline", nargs="+",default=[])
    opt = cli.parse_args()
    rows, meta = labelled(opt.folder,opt.work,opt.name)
    ratings = {}
    for name in opt.prior or [opt.name]:
        ratings.update(json.loads((opt.folder/(name+"_t5.json")).read_bytes()))
    for r in rows:
        reverse,direct = ratings[r["id"]]
        r["direction"] = direct-reverse
    reference = []
    for name in opt.baseline:
        reference.extend(read(opt.work/(name+".json"),opt.folder/(name+".json")))
    summary = point(rows,meta["words"],meta["inputs"],reference or None)
    if {r["family"] for r in rows} >= {"news","wiki"}:
        for name,families in (("development",{"news","wiki"}),("A",{"syntagrus"})):
            part = [r for r in rows if r["family"] in families]
            earlier = [r for r in reference if r["family"] in families]
            count = sum(d["words"] for d in meta["docs"] if d["family"] in families)
            summary[name] = point(part,count,meta["inputs"],earlier or None)
    dump(opt.folder/(opt.name+"_point.json"),summary)
    for k,data in summary.items():
        if "total" not in data:
            data = data["all"]
        item = data["total"]
        print(k,item["reviewed"]["pairs"],item["pairs"],item["meaning_risk"],item["grammar_risk"],
              data["no_changed_digits"]["reviewed"]["pairs"])
