"""Measure standalone and combined S93/ruT5 screens on a pre-graded pool."""
import argparse
import json
from pathlib import Path

from .ensemble import rank
from .paired import labelled
from .report import auc, group, valid
from .train import dump


def ratings(rows, words, rank_map, t5_map):
    for row in rows:
        row["s93"] = rank_map[row["id"]]
        reverse, direct = t5_map[row["id"]]
        row["direction"] = direct-reverse
        row["joint"] = row["s93"]+.25*row["direction"]
    summary = dict(total=group(rows,words),auroc={},screens={})
    for key in ("s93","direction","joint"):
        summary["auroc"][key] = dict(all=auc(rows,lambda r:r[key],valid),
                                     meaning=auc(rows,lambda r:r[key],lambda r:r["meaning"]))
    for key, threshold in (("s93",-1), ("joint",-1), ("direction",0), ("direction",-2.5)):
        part = [r for r in rows if r[key] >= threshold]
        summary["screens"][f"{key} >= {threshold}"] = group(part, words)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("names",nargs="+")
    cli.add_argument("--base",type=Path)
    cli.add_argument("--network",type=Path)
    opt = cli.parse_args()
    for name in opt.names:
        rows,metadata = labelled(opt.folder,opt.work,name)
        path = opt.folder/(name+"_s93.json")
        rank_map = rank(rows,opt.base,opt.network,path) if opt.network else json.loads(path.read_bytes())
        t5_map = json.loads((opt.folder/(name+"_t5.json")).read_bytes())
        summary = ratings(rows,metadata["words"],rank_map,t5_map)
        dump(opt.folder/(name+"_ratings.json"),summary)
        print(name,summary["auroc"])
        for key,data in summary["screens"].items():
            print(key,data["pairs"],data["reviewed"]["pairs"],data["meaning_risk"],data["grammar_risk"])
