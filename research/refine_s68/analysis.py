"""Reproduce the two S68 pre-registered pilot gates and compact observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .graphs import SCOPES, NAMES, HERE, save
from .edits import RULE_NAMES
from .replay import summary

CORE = ("ru-wiki", "en-chat")
TRANSFER = ("ru-gazeta", "ru-sberquad", "en-squad", "en-cnn")
EXPECTED = {*CORE,*TRANSFER,"ru-chat","ru-human","en-human"}


def compact(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,
                               separators=(",",":"))+"\n")


def forecast(graphs, replay):
    if set(graphs) != EXPECTED or sum(s["meta"]["n"] for s in graphs.values()) != 46252:
        raise ValueError("incomplete negative controls")
    if len(replay["rows"]) != 96 or replay["repeats"] != 256 or replay["summary"] != summary(replay["rows"]):
        raise ValueError("incomplete response controls")
    result = {}
    for ix,a in enumerate(("0.01","0.001")):
        rate = {name:{rule:row["methods"][rule]["laws"][ix]["sd"] for rule in NAMES}
                for name,row in graphs.items()}
        effects = {k:{name:1-v[k]/v["H"] for name,v in rate.items()} for k in NAMES}
        checks = {}
        for rule,change in effects.items():
            older = {s:v for s,v in change.items() if s not in TRANSFER}
            external = [change[s] for s in TRANSFER]
            checks[rule] = dict(S53=min(older.values())>=-.10 and
                                all(older[s]>=(.25,.15)[ix] for s in CORE),
                                S66=min(external)>=-.10 and
                                sum(v>=(.20,.10)[ix] for v in external)>=3)
        response = {}
        for rule in RULE_NAMES:
            obs = replay["summary"]
            differences = {k:line["methods"][rule][a]["worst"]-line["methods"]["H"][a]["worst"]
                           for k,line in obs.items()}
            row = {mode:mean(l["methods"][rule][a][mode] for l in obs.values())
                   for mode in ("clean","worst","del","sub","ins")}
            row.update(minimum=min(differences.values()),delta=mean(differences.values()),
                       cpu_delta=differences["cpu-ar4-ru-existing"])
            if ix == 0:
                row["pass"] = row["minimum"]>=-.05 and row["delta"]>=-.03 and row["cpu_delta"]>=-.03
            response[rule] = row
        result[a] = dict(sd=rate,reduction=effects,check=checks,power=response)
    for rule in SCOPES:
        passed = all(all(v["check"][rule].values()) for v in result.values()) and result["0.01"]["power"][rule]["pass"]
        print(rule,passed,round(result["0.01"]["power"][rule]["delta"],5))
    return result


def run(folder, dest):
    graphs = json.loads((folder/"graphs.json").read_bytes())
    replay = json.loads((folder/"replay.json").read_bytes())
    report = forecast(graphs,replay)
    save(dest/"forecast.json",report)
    compact(dest/"graphs.json",graphs)
    compact(dest/"replay.json",replay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--dest",type=Path,default=HERE)
    run(**vars(cli.parse_args()))
