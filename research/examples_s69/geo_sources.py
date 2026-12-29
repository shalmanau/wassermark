"""Freeze a bilingual matching checked against the World Bank country API."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unicodedata
from xml.etree import ElementTree as ET


DIGESTS = {
    "country.xml":"5cc1cd658ef615d9c6a03f63b4465fa61ae6b6cc0e875e186221eb9a1dd5d831",
    "countries.json":"a893ca234f5069745c6bdb14568fb7e75a7ba4c9182cf151edab297931a8da18",
    "population.json":"ed65748e37f59a557373e24c419d6a463fbbd9713305989a6453ccc231a8ff18",
}

# Transition to another capital or contested seat of national government.
# These exclusions are conservative, not a statement of political status.
EXCLUDE = {"ID","EG","SD"}
LABELS = ("country_en","country_ru","capital_en","capital_ru")


def key(word):
    return "".join(x for x in unicodedata.normalize("NFD",word.casefold())
                   if not unicodedata.combining(x))


def build(source, target, strict=True):
    for name,digest in DIGESTS.items():
        check = hashlib.sha256((source/name).read_bytes()).hexdigest()
        if strict and check!=digest:
            raise ValueError(f"{name} has changed")
    db = [{k.attrib["name"]:k[0].text for k in row}
          for row in ET.parse(source/"country.xml").getroot().findall(".//{*}result")]
    wb = {i["iso2Code"]:i for i in json.loads((source/"countries.json").read_text())[1]}
    pop = {i["country"]["id"]:i["value"] for i in
           json.loads((source/"population.json").read_text())[1] if i["value"]}
    multi = Counter(x["iso"] for x in db)
    data = [x for x in db if x["iso"] in pop and x["iso"] in wb and multi[x["iso"]]==1
            and all(x[t].isalpha() for t in LABELS)]
    data.sort(key=lambda i:(-pop[i["iso"]],i["iso"]))
    seen = set()
    skipped = []
    with target.open("w",encoding="utf-8") as file:
        w = csv.writer(file,lineterminator="\n")
        w.writerow(("num","iso","country_qid","capital_qid",*LABELS))
        n = 0
        for row in data:
            iso = row["iso"]
            keys = {key(row[t]) for t in LABELS}
            capital = key(wb[iso]["capitalCity"])
            if iso in EXCLUDE or len(keys)!=4 or keys&seen or (
                key(row["capital_en"]) != {"kiev":"kyiv"}.get(capital,capital)):
                skipped.append(iso)
                continue
            n += 1
            seen.update(keys)
            w.writerow((n,iso,row["country"].split("/")[-1],row["capital"].split("/")[-1],
                        *(row[t] for t in LABELS)))
            if n==59:
                break
    print(len(db),len(data),skipped)
    if n!=59:
        raise ValueError("Insufficient admissible matching")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--refreshed",action="store_true")
    args=p.parse_args()
    build(args.source,args.target,not args.refreshed)
