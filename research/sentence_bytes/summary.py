"""Reproduce the S12 tables and post-hoc paired sign bounds from aggregate files."""
from collections import Counter
import json
from statistics import median

from scipy.stats import binomtest

from .common import FOLDER, NAMES


def sign_upper(a,b,n=256):
    # Margins were retained. Maximise over the unrecorded overlap.
    return max(binomtest(a-j,a+b-2*j,.5,alternative="greater").pvalue
               for j in range(max(a+b-n,0),min(a,b)+1))


def aggregate(report):
    for profile,materials in report.items():
        rows = [r for source in materials.values() for r in source.values()]

        def stats(key):
            return sum((Counter(r[key]["stats"]) for r in rows),Counter())

        def events(label):
            return sum((Counter(r["events"].get(label,{}).get("stats",{})) for r in rows),Counter())

        print(profile,dict(stats("primary")),dict(stats("random_32")),dict(stats("random_64")))
        print({k:dict(events(k)) for k in ("replace","lost","added","all")})
        if stats("primary")["ok"]:
            metric = median(r["primary"]["writer"]["median_us"] for r in rows)
            read = median(r["events"]["replace"]["read"]["median_us"] for r in rows)
            changes = sum(r["primary"]["changes"] for r in rows)/stats("primary")["ok"]
            print(f"median CPU [µs] send {metric:.2f} read {read:.2f} mean edits {changes:.3f}")


def main():
    aggregate(json.loads((FOLDER/"pilot.json").read_text()))
    cap = json.loads((FOLDER/"capacity.json").read_text())["independent"]
    for name in NAMES:
        a,b = (cap[p][name]["8"]["all_values"] for p in ("A","A5"))
        if a > b:
            print(name,a,b,"one-sided post-hoc bound",sign_upper(a,b),
                  "A 95% CI",binomtest(a,256).proportion_ci())
    grades = json.loads((FOLDER/"grades.json").read_text())
    for x in grades:
        print("masked",x["id"],22-len(x["unnatural"]),"of 22",x["errors"])


if __name__ == "__main__":
    main()
