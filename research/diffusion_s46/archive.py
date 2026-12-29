"""Public marked archives and held-out null texts. No generated text in output."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from research.payload_boundary.reader import KEYS, secret
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import words
from .reader import ALPHAS, METHODS, read
from .train import load, pack, tokenizer

HERE = Path(__file__).parent
REFERENCE = json.loads((HERE.parent/"word_calibration/data.json").read_bytes())
TABLE_SHA = "1f6f470d27a87ed296568a0bf475cc56521b9c9010a8664d6357817c51f63df2"


def prior(path):
    table = load(path)
    if hashlib.sha256(pack(table)).hexdigest() != TABLE_SHA:
        raise ValueError("OPUS forecast content does not match protocol")
    return table


def summarize(rows, intervals=False):
    p = np.asarray([[row["p"][m] for m in METHODS] for row in rows])
    summary = dict(n=len(rows))
    for k in ("words","n","coverage","top","hard","match","var"):
        name = k if k != "n" else "cells"
        summary[name] = sum(row["layout"][k] for row in rows)
    for i, method in enumerate(METHODS):
        a = p[:,i]
        stat = -np.log10(a)
        entry = dict(count=[int((a<=level).sum()) for level in ALPHAS],
                     median=round(float(np.median(stat)),5),mean=round(float(stat.mean()),5))
        if intervals:
            entry["ci95"] = [list(binomtest(c,len(a)).proportion_ci()) for c in entry["count"]]
        summary[method] = entry
    return summary


def archived(tok, table, output):
    rows = []
    hashes = {}
    races = {}
    for series, lang in (("word_boundary","ru"),("word_boundary_en","en")):
        path = HERE.parent/series/"answers.json"
        hashes[series] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in json.loads(path.read_bytes()):
            if row["arm"] not in ("tracks","plain"):
                continue
            key = row["key"]
            if key not in races:
                race = TrackRace(tok, secret(key))
                races[key] = race, TrackReader(race,mode="rim1")
            race, reader = races[key]
            for length in (32,48,96,None):
                text = row["text"]
                layout, p = read(race,table,text,length)
                if p["rim1"] != reader.detect(" ".join(words(text)[:length])):
                    raise ValueError("rim1 parity failure")
                rows.append(dict(group=lang+"-"+row["model"],source=row["source"],
                                 arm=row["arm"],key=key,length=length or "full",p=p,layout=layout))
    assert len(rows)==36*2*4
    report = {}
    for arm in ("tracks","plain"):
        base = [r for r in rows if r["arm"]==arm]
        report[arm] = {}
        for length in (48,32,96,"full"):
            subset = [r for r in base if r["length"]==length]
            assert len(subset)==36
            report[arm][length] = {
                group:summarize([r for r in subset if group=="all" or r["group"]==group])
                for group in ("all","ru-ar","en-ar","en-fast")}
    output.write_text(json.dumps(dict(inputs=hashes,summary=report,rows=rows),indent=1)+"\n")
    for length, values in report["tracks"].items():
        print(length, [values["all"][k]["count"] for k in METHODS])
    for group, values in report["tracks"][48].items():
        print(group, [values[k]["count"] for k in METHODS],values['cells'],
              values['coverage'],values['top'],values['hard'],values['match'],round(values['var']))


def null(tok, table, corpus, output):
    races = [TrackRace(tok,secret(k)) for k in KEYS]
    n = REFERENCE["half"]
    report = {}
    for group in ("human","chat","wiki"):
        path = corpus/(group+".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE["groups"][group]["sha"]:
            raise ValueError("null source mismatch")
        sample = json.loads(path.read_bytes())
        assert len(sample)==2*n
        start = time.perf_counter()
        values = []
        for j, (_, text) in enumerate(sample[n:]):
            x,p = read(races[j%len(races)],table,text,48)
            values.append(dict(layout=x,p=p))
        elapsed = time.perf_counter()-start
        report[group] = summarize(values,intervals=True)
        print(group,round(1000*elapsed/n,3),"ms/item",
              [report[group][k]["count"] for k in METHODS],flush=True)
    output.write_text(json.dumps(dict(reference=REFERENCE,keys=KEYS,
                                      count_limit=48,summary=report),indent=1)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("table",type=Path)
    parser.add_argument("--null",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    tok = tokenizer(args.tokenizer)
    table = prior(args.table)
    if args.null:
        null(tok,table,args.null,args.output or HERE/"null.json")
    else:
        archived(tok,table,args.output or HERE/"archive.json")


if __name__=="__main__":
    main()
