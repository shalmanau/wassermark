"""S22e. Couple all forecast and edit variants using exactly the same random field."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import gammainccinv

from research.competitor_rank.proxy import load
from research.competitor_rank.restore import items, SLICES, TAGS, SOURCES, REPEATS
from research.visible_race.screen import check
from wassermark.competitor_rank import baseline_mean,conditional_mean,fisher_observed,fisher_rank
from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary


SEED,DRAWS = 22731,256
LIMIT = .331634554212314
LEVELS = (.001,.01)


def generate(row,a,requested,extra):
    """E conditional on all observed wins W, including W as a possible competitor."""
    seed = [SEED,row["index"],row["repeat"],a[0]+1,a[1]]
    rng,ordinary,extension = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    result = {}
    if requested:
        p = dict(requested["p"])
        ids = sorted(p)
        weights = np.array([p[j] for j in ids])
        minimum = rng.exponential(size=DRAWS)
        residual = rng.exponential(size=(len(ids),DRAWS))
        residual[ids.index(requested["winner"])] = 0.
        clocks = weights[:,None]*minimum+residual
        result.update(zip(ids,clocks,strict=True))
    for own,tokens in ((ordinary,extra[0]),(extension,extra[1])):
        ids = sorted(tokens.difference(result))
        result.update(zip(ids,own.exponential(size=(len(ids),DRAWS)),strict=True))
    return result


def competition(clocks,h):
    return np.minimum.reduce([clocks[j]/p for j,p in h.items()])


def compare(real,h,q):
    union = sorted(real.keys()|h.keys())
    target = np.array([real.get(i,0.) for i in union])
    forecast = np.array([h.get(i,0.) for i in union])
    distance = .5*float(np.abs(target-forecast).sum())
    answer = Counter(available=1,distance=distance,
                     below_mean=int(distance<=LIMIT),below_tail=int(distance<=.5))
    # A rounded mass of 1 occurs on near-deterministic rows. The comparison
    # then has zero mean increment in the continuous limit.
    delta = (conditional_mean(q,target,forecast)-baseline_mean(q) if q<1 else 0.)
    ideal = (1.-math.log(q)-baseline_mean(q) if q<1 else 0.)
    answer.update(delta=delta,ideal=ideal,positive=int(delta>1.e-10))
    return answer


def trial(tok,name,row,proxy=None):
    methods = ["s5","oracle"]+(["rank","hedged"] if proxy else [])
    known = {tuple(f["address"]):f for f in row["field"]}
    check(len(known)==len(row["field"]),"repeated address")
    tasks = defaultdict(list)
    details = {}
    outcomes = {}
    for tag,ids in row["views"].items():
        addresses = LocalRace.addresses(ids)
        check(len(set(addresses))==len(ids),"input reuses a competition")
        if proxy:
            alts,sec,prep = load(proxy/f"{name}-{tag}.npz",tok,ids)
        else:
            alts,sec,prep = [{} for _ in ids],0.,0.
        for a,k,h in zip(addresses,ids,alts,strict=True):
            check(k not in h,"outcome also occurs in competitor field")
            tasks[a].append((tag,k,h))
        details[tag] = dict(n=len(ids),cpu=sec,project=prep,
                            unique=Counter(),repeated=Counter())
        outcomes[tag] = {m:np.zeros(DRAWS) for m in methods}
    for a,items_at_address in tasks.items():
        union = ({k for _,k,_ in items_at_address},
                 set().union(*(h.keys() for _,_,h in items_at_address)))
        req = known.get(a)
        clocks = generate(row,a,req,union)
        if req:
            p = dict(req["p"])
            w = req["winner"]
            rest = math.fsum(u for j,u in p.items() if j!=w)
            real = {j:u/rest for j,u in p.items() if j!=w}
        for tag,k,h in items_at_address:
            detail = details[tag]["repeated" if a[1] else "unique"]
            hit = req is not None and k==w
            detail.update(total=1,marked=int(hit),offered=int(bool(h)))
            orig = fisher_observed(clocks[k])
            at = outcomes[tag]
            at["s5"] += orig
            if hit:
                at["oracle"] += fisher_rank(clocks[k],competition(clocks,real))
                if h:
                    detail.update(compare(real,h,p[k]))
            else:
                at["oracle"] += orig
            if proxy:
                if h:
                    other = competition(clocks,h)
                    rank = fisher_rank(clocks[k],other)
                    hedge = fisher_rank(clocks[k],other,1.)
                    detail.update(sum_change=float((rank-orig).mean()),
                                  sum_soft=float((hedge-orig).mean()))
                else:
                    rank = hedge = orig
                at["rank"] += rank
                at["hedged"] += hedge
    for tag,scores in outcomes.items():
        info = details[tag]
        n = info["n"]
        info["z"] = {m:float((v.mean()-n)/math.sqrt(n)) for m,v in scores.items()}
        info["levels"] = {}
        for alpha in LEVELS:
            base = f"{tag.split('-')[0]}-clean"
            threshold = gammainccinv(n,alpha/3.)
            anchor = gammainccinv(details[base]["n"],alpha/3.)
            reference = scores["s5"]>=threshold
            verdict = {}
            for m,s in scores.items():
                status = s>=threshold
                verdict[m] = dict(pass_count=int(status.sum()),
                       retained=int((status&(outcomes[base][m]>=anchor)).sum()),
                       additional=int((status&~reference).sum()),lost=int((~status&reference).sum()))
            info["levels"][str(alpha)] = verdict
    return details


def aggregate(rows):
    methods = tuple(rows[0]["z"])
    result = dict(texts=len(rows),conditional=len(rows)*DRAWS,
                  mean_units=sum(z["n"] for z in rows)/len(rows),
                  forecast_seconds=sum(z["cpu"] for z in rows),
                  projection_seconds=sum(z["project"] for z in rows),levels={},z={})
    for key in ("unique","repeated"):
        totals = Counter()
        for row in rows:
            totals.update(row[key])
        if totals["available"]:
            n = totals["available"]
            totals["mean_distance"] = totals["distance"]/n
            totals["mean_delta"] = totals["delta"]/n
            totals["mean_ideal"] = totals["ideal"]/n
        result[key] = totals
    for m in methods:
        result["z"][m] = sum(r["z"][m] for r in rows)/len(rows)
    for alpha in map(str,LEVELS):
        level = result["levels"][alpha] = {}
        for m in methods:
            c = Counter()
            for row in rows:
                c.update(row["levels"][alpha][m])
            c["gain"] = (c["additional"]-c["lost"])/(DRAWS*len(rows))
            level[m] = c
    return result


def run(tokenizer,paths,folder,out,proxy=None,oracle=None):
    mode = "proxy" if proxy else "oracle"
    if proxy:
        reference = json.loads(oracle.read_bytes())
        meta = json.loads((proxy/"meta.json").read_bytes())
        check(len(meta["records"])==72,"missing proxy predictions")
    tok = vocabulary(tokenizer)
    folder.mkdir(exist_ok=True,parents=True)
    by_name = {}
    for name,row in items(paths):
        path = folder/f"{mode}-{name}.json"
        if not path.exists():
            result = trial(tok,name,row,proxy)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
        result = json.loads(path.read_bytes())
        if proxy:
            for tag,item in result.items():
                for alpha,counts in item["levels"].items():
                    for method in ("s5","oracle"):
                        previous = reference["rows"][name][tag]["levels"][alpha][method]
                        check(previous==counts[method],"different coupled random fields")
        by_name[name] = result
        print(name,flush=True)
    summary = {}
    for src in ("all",*SOURCES):
        entry = summary[src] = {}
        for view in TAGS:
            rows = [r[f"{length}-{view}"] for name,r in by_name.items()
                    for length in SLICES if src=="all" or name.startswith(src+"-")]
            entry[view] = aggregate(rows)
    effects = {}
    for method in ("oracle","rank","hedged") if proxy else ("oracle",):
        effects[method] = {v:summary["all"][v]["levels"]["0.001"][method]["gain"] for v in TAGS}
    gate = dict(oracle_gain=max(effects["oracle"][t] for t in ("clean","forced"))>=.03)
    if proxy:
        gate["rank_gain"] = min(effects["rank"][t] for t in ("clean","forced"))>=.05
    report = dict(seed=SEED,draws=DRAWS,repeats=REPEATS,stage=mode,gain=effects,
                  gate=gate,summary=summary,rows=by_name,
                  paths=json.loads((paths/"manifest.json").read_bytes()))
    if proxy:
        ms = [z["cpu_seconds"]*1000/z["n"] for z in meta["records"].values()]
        report["forecast"] = {k:v for k,v in meta.items() if k!="records"}
        report["forecast"]["median_ms_per_id"] = median(ms)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(effects,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","paths","folder","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--proxy",type=Path)
    p.add_argument("--oracle",type=Path)
    run(**vars(p.parse_args()))
