"""Combine independent outputs by exact original sentence and edited text."""
import argparse
import json
from pathlib import Path
import re
import time

from .report import compare, group, subsets, valid, auc
from .review import decode, read, sample
from .train import dump


def collected(folder, work, names):
    groups = {}
    docs = None
    for name in names:
        pilot = folder/(name+".json")
        rows = read(work/(name+".json"), pilot)
        grades = decode(rows,sample(rows),folder/(name+"_grades.json"))
        scores = json.loads((folder/(name+"_t5.json")).read_bytes())
        sources = json.loads(pilot.read_bytes())["docs"]
        current = [(d["id"], d["family"], d["sentences"], d["words"]) for d in sources]
        if docs is not None and docs != current:
            raise ValueError("Mismatched sources")
        docs = current
        for i,row in enumerate(rows):
            key = row["id"]
            reverse, direct = scores[key]
            if key not in groups:
                groups[key] = dict(row, **{k:g for k,g in grades[i].items() if k != "id"},
                                   direction=direct-reverse, votes=[])
            target = groups[key]
            if (any(target[k] != row[k] for k in ("from", "to", "doc", "sentence", "start", "end"))
                    or target["direction"] != direct-reverse
                    or any(target[k] != g for k,g in grades[i].items())):
                raise ValueError("Conflicting data")
            target["votes"].append(name)
            if row["cost"] < target["cost"]:
                target.update(cost=row["cost"], audit=row["audit"], kind=row["kind"])
    return list(groups.values()), sum(d[-1] for d in docs)


def rank(rows, base, network, path):
    from research.meaning_ranking.eval import Ranker, focus, score, tokenizer, torch

    torch.set_num_threads(1)
    net = Ranker(base)
    net.restore(network)
    net.eval()
    tok = tokenizer(base)
    start = time.process_time()
    results = score(net,tok,[focus(r["from"],r["to"],0) for r in rows])
    marks = {r["id"]: s for r,s in zip(rows,results,strict=True)}
    dump(path, marks)
    print("S93",len(rows),round(time.process_time()-start,2),flush=True)
    return marks


def measures(rows, words, baseline):
    result = dict(total=group(rows, words), comparison=compare(rows,baseline,words),
                  by_votes=subsets(rows,lambda r:"+".join(r["votes"])),
                  no_changed_digits=group([r for r in rows if not re.search(
                      r"\d",r["from"][r["start"]:r["end"]])],words))
    result["auroc"] = {}
    for key in ("agreement", "cost", "direction", "s93", "joint"):
        def ranker(r):
            if key == "cost":
                return -r[key]
            if key == "agreement":
                return len(r["votes"])
            return r[key]
        result["auroc"][key] = dict(valid=auc(rows,ranker,valid),
                                    meaning=auc(rows,ranker,lambda r:r["meaning"]))
    result["screens"] = {}
    for key, threshold in (("s93",-1), ("joint",-1), ("direction",0), ("direction",-2.5)):
        part = [r for r in rows if r[key] >= threshold]
        result["screens"][f"{key} >= {threshold}"] = group(part, words)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "work", "ranking", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--names", nargs="+", default=["second", "third"])
    cli.add_argument("--baseline", default="baseline")
    cli.add_argument("--base", type=Path)
    cli.add_argument("--network", type=Path)
    opt = cli.parse_args()
    rows, words = collected(opt.folder,opt.work,opt.names)
    reference = opt.baseline+".json"
    baseline = read(opt.work/reference,opt.folder/reference)
    if opt.network:
        scores = rank(rows, opt.base, opt.network, opt.ranking)
    else:
        scores = json.loads(opt.ranking.read_bytes())
    for r in rows:
        r["s93"] = scores[r["id"]]
        r["joint"] = r["s93"]+.25*r["direction"]
    summary = {}
    for name,part in (("all",rows),("consensus",[r for r in rows if len(r["votes"]) == len(opt.names)])):
        stats = measures(part,words,baseline)
        summary[name] = stats
        print(name,stats["total"],stats["auroc"],sep="\n")
        for key,data in stats["screens"].items():
            print(key,data["pairs"],data["reviewed"]["pairs"],data["meaning_risk"],data["grammar_risk"])
    dump(opt.output,summary)
