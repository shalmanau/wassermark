"""Aggregate S12r matched transfers, paired changes and fixed-key controls."""
from collections import Counter
import json
from statistics import mean

from .common import FOLDER
from .summary import aggregate


def main():
    report = json.loads((FOLDER/"rate_pilot.json").read_text())
    aggregate(report)
    records = [json.loads(x) for x in (FOLDER/"rate_cases.jsonl").read_text().splitlines()]
    detail = {}
    for profile in report:
        d = detail[profile] = {(row["material"],row["seed"],x["id"]):x
                               for row in records if row["profile"] == profile for x in row["primary"]}
        print(profile)
        for msg in ("парк","raw_парк","ёж","research","science","five","seven"):
            x = [v["changed"] for k,v in d.items() if k[2]==msg and v["status"]=="ok"]
            print(msg,len(x),round(mean(x),2) if x else None)
    for first,second in (("Ar","A"),("Br","B")):
        x,y = detail[first],detail[second]
        assert set(x)==set(y)
        print(first,second,Counter((x[k]["status"]=="ok",y[k]["status"]=="ok") for k in x))
        for k in x:
            assert x[k]["data"]==y[k]["data"]

    cap = json.loads((FOLDER/"rate_capacity.json").read_text())
    print(cap["gain"])
    for k,item in cap["fixed"]["Ar"].items():
        print(k,{name:[values[str(tag)]["available"] == values[str(tag)]["total"]
                      for tag in (4,8,9,10)] for name,values in item.items()})
    neg = json.loads((FOLDER/"rate_negative.json").read_text())
    for name,x in neg["profiles"].items():
        print(name,x["hits"],x["n"],x["eligible"],x["min_adjusted"])


if __name__ == "__main__":
    main()
