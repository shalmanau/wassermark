"""Small machine-readable S53 result. All rates are fractions, never percentages."""
from pathlib import Path
import json

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def build():
    result = {"unit":"fraction","post_hoc_explanation":True,"controls":{},"examples":[]}
    flagged = {"raw":0,"calibrated":0}
    reductions = []
    for lang in ("ru","en"):
        data,explain = read(lang+".json"),read(lang+"_explain.json")
        for t in data["checks"]:
            flagged[t["mode"]] += int(t["flag"])
        for src,row in data["summary"].items():
            pair = result["controls"][lang+"_"+src] = {}
            for left,right in zip(row["H"]["laws"],row["mask"]["laws"],strict=True):
                a = str(left["level"])
                detail = explain[src][a]
                ratio = 1-right["sd"]/left["sd"]
                reductions.append(ratio>=(
                    (.25 if a=="0.01" else .15) if (lang,src) in (("ru","wiki"),("en","chat"))
                    else -.1))
                pair[a] = dict(sd=left["sd"],masked_sd=right["sd"],reduction=ratio,
                               explained=detail["excluded_fraction"])
                for c in detail["cases"]:
                    if (lang,src,c["key"]) not in (("ru","wiki",634781),("en","chat",635309),
                                                   ("en","chat",635317)):
                        continue
                    corrected = {r["reader"]:r["hits"] for r in data["checks"] if r["source"]==src
                                 and str(r["alpha"])==a and r["key"]==c["key"]
                                 and r["mode"]=="calibrated"}
                    result["examples"].append(dict(lang=lang,source=src,level=float(a),**c,
                                                   n=row["H"]["n"],adjusted=corrected))
    result["flagged_of_60"] = flagged
    data = read("cpu.json")
    parent = read("../word_pivots/conditional_cpu.json")
    reference = {r["id"]:r["probabilities"]["full"]["H"] for r in parent["rows"]}
    assert parent["repeats"]==data["repeats"]==256 and len(data["rows"])==len(reference)==12
    assert all(r["values"]["H"]["raw"]==reference[r["id"]] for r in data["rows"])
    group = data["summary"]["ar4-ru-existing"]
    power = result["conditional_local_12"] = {}
    for mode in ("raw","adjusted"):
        power[mode] = {}
        for a in ("0.01","0.001"):
            h,m = [group[k][a][mode] for k in ("H","mask")]
            power[mode][a] = {"clean_H":h["clean"], "clean_mask":m["clean"],
                              "worst_H":h["worst"], "worst_mask":m["worst"],
                              "loss_worst":h["worst"]-m["worst"]}
    result["gates"] = dict(sd=all(reductions),no_adjusted_excess=not flagged["calibrated"],
                           raw_loss=power["raw"]["0.01"]["loss_worst"]<=.03,
                           adjusted_loss=power["adjusted"]["0.01"]["loss_worst"]<=.05)
    result["advance"] = all(result["gates"].values())
    return result


if __name__=="__main__":
    (HERE/"summary.json").write_text(json.dumps(build(),allow_nan=False,indent=2)+"\n")
