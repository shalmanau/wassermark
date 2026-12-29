"""One row per fixed-key attempt, including each explicit refusal."""
import csv
from pathlib import Path

from .engine import PROFILES, shift
from .run import read


def ledger(items, grades, path):
    codes = {tuple(key):g["grade"] for g in grades for key in g["links"]}
    with path.open("w",encoding="utf-8",newline="") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow("id arm scope profile seed shift formal examined status steps edits patches sentences meaning language natural".split())
        for row in items:
            for scope in ("all","single"):
                if scope not in row:
                    continue
                data = row[scope]
                for profile in PROFILES:
                    if profile not in data:
                        continue
                    for t in data[profile]["trials"]:
                        i = row["id"],row["arm"],profile,t["seed"]
                        status = "read" if t["target"] else "cap" if data["formal"]>data["examined"] else "exhausted"
                        code = codes.get(i,"   ") if scope=="all" else "   "
                        writer.writerow([i[0],i[1],scope,profile,t["seed"],shift(t["seed"]),
                                         data["formal"],data["examined"],status,
                                         t.get("steps",data["examined"]),
                                         *(t.get(k,"") for k in ("edits","patches","sentences")),
                                         *(b.strip() for b in code)])


if __name__=="__main__":
    ledger(read("results.json"),read("grades.json"),Path(__file__).parent/"attempts.csv")
