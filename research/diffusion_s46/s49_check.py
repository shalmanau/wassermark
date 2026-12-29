"""Reconcile S49 GPU controls. No generated text or per-key secrets are read."""
from __future__ import annotations

import json
from pathlib import Path


HERE=Path(__file__).parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def percent(rates,decimals=2):
    return " / ".join(f"{r*100:.{decimals}f}" for r in rates).replace(".",",")


def reconcile(series):
    audit=read(f"../trace_s49/audit_{series}.json")["files"]
    grades=read(f"../trace_s49/quality_{series}.json")
    t,b,l,j,k=[read(f"{series}_{kind}.json") for kind in ("trace","bridge","loser","joint","step")]
    paths={n for n in audit if n.endswith(".npz")}
    assert len(paths)==(48 if series=="ar4" else 24)
    assert all({r["file"] for r in procedure["rows"]}==paths for procedure in (t,b,l,j,k))
    assert all(audit[r["file"]]==r["sha"] for procedure in (t,b) for r in procedure["rows"])
    assert all(len(procedure["rows"])==len(paths) for procedure in (t,b,j,k))
    assert len(l["rows"])==2*len(paths)
    if series=="paired":
        reach=read("paired_reach.json")["summary"]["fast-en-existing"]["F4"]
        assert reach["new_answers"]>=2
        assert all(b["summary"]["fast-en-existing"]["F4"][n]==v for n,v in reach.items())
    steps={r["file"]:r for r in k["rows"]}
    losers={(r["file"],r["group"].split("/")[-1]):r for r in l["rows"]}
    assert len(losers)==len(l["rows"])
    for row in t["rows"]:
        name=row["file"]
        for n in ("48","full"):
            assert row[n]["counts"]["exp"]==losers[name,n]["counts"]["0.0"]
        for level,index in (("0.01",0),("0.001",1)):
            assert abs(steps[name][level]["EXP"][0]-row["48"]["counts"]["rim1"][index]/256)<1e-8
    for family,trace in t["summary"].items():
        group=[r for r in t["rows"] if r["family"]==family]
        good=[r for r in group if all(grades[person]["rows"][r["file"][:-4]]["marks"]=="11111"
                                       for person in ("1","2"))]
        assert len(group)==12
        full=[sum(r["full"]["counts"]["rim1"][i] for r in good)/(12*256) for i in (0,1)]
        x=trace["48"]
        y=x["rates"]
        f=b["summary"][family]
        alt=l["summary"][family+"/48"]
        end=j["summary"][family]["48"]
        walk=k["summary"][family]
        assert walk["n"]==alt["texts"]==f["n"]==len(group)
        price=walk["0.01"]
        assert abs(price["EXP"]["aligned"][0]-y["rim1"][0])<1e-6
        out={"family":family,
             "quality":[str(len(good)),percent(trace["full"]["rates"]["rim1"]),percent(full)],
             "baseline":[percent(y[n]) for n in ("rim1","exp","skip","S46-D","S46-N","known_normal")],
             "coverage":[f"{x['aligned']} / {x['heads']}",f"{x['known_bits']/12:.2f}",str(walk["short"])],
             "side":[percent(f[m]["48"]) for m in ("F0","F3","F4")]+
                    [percent(alt["counts"]["0.125"]),str(alt["derivative_positive"][0])],
             "adapt":[percent(end["0.01"]["delta"][m],3) for m in ("S15","J-H","upper")]+
                [percent(price[m]["delta"],3) for m in ("J-H","K-C","K-B")]+
                [percent(price["K-C"]["min_delta"],3),
                 percent(walk["0.001"]["K-C"]["delta"],3)]}
        checks=[]
        for level in ("0.01","0.001"):
            data=walk[level]
            checks.append({
                "min_clean":data["K-C"]["min_delta"][0],
                "min_robust":data["K-B"]["min_delta"][1],
                "gain_terminal":data["K-C"]["delta"][0]-data["J-H"]["delta"][0],
                "robust_terminal":data["K-B"]["delta"][1]-data["J-H"]["delta"][1],
                "gap_five":data["K-C"]["delta"][0]-data["K-C5"]["delta"][0]})
        out["checks"]=checks
        yield out


if __name__=="__main__":
    result=list(reconcile("ar4"))+list(reconcile("paired"))
    for section in ("quality","baseline","coverage","side","adapt"):
        for item in result:
            print("| "+" | ".join([item["family"]]+item[section])+" |")
        print()
    print("Maximum gain vs J-H, clean and erasure in pp at 1%:",[
            max(item["checks"][0][m] for item in result)*100 for m in ("gain_terminal","robust_terminal")])
    print("Largest clean gap between all and last five at 1%, pp:",
            max(abs(item["checks"][0]["gap_five"]) for item in result)*100)
