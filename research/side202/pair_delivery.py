"""Printed protected texts, same pair identity and at most four write attempts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .channel import Writer
from .delivery import trial
from .joint import Joint, original_options
from .samples import HERE, documents


def outcomes(row, writer, book, message, method):
    options = (Joint(book).options(message) if method == "joint"
               else original_options(book, message))
    if not options:
        return [dict(outcome="unsupported")]
    history = []
    for packet in options[:4]:
        result = trial(row, writer, book, message, method, packet=packet)
        history.append(result)
        if result["outcome"] == "ok":
            break
    return history


def aggregate(data):
    summary = {}
    for budget, index in (("one", 0), ("four", -1)):
        summary[budget] = {}
        for method in ("hybrid", "joint"):
            cells = [doc[method][index] for doc in data.values()]
            success = [x for x in cells if x["outcome"] == "ok"]
            tries = [doc[method][:1] if index == 0 else doc[method]
                     for doc in data.values()]
            summary[budget][method] = dict(
                counts=dict(Counter(x["outcome"] for x in cells)),
                changed=dict(Counter(x["changed"] for x in success)),
                direct=sum(x["pointer"] for x in success),
                changed_symbol=sum(x.get("different", 0) for x in success),
                median_edits=median(x["edits"] for x in success) if success else None,
                attempts=dict(Counter(x["outcome"] for t in tries for x in t)),
            )
        summary[budget]["paired_joint_first"] = dict(Counter(
            ("1" if doc["joint"][index]["outcome"] == "ok" else "0")
            + ("1" if doc["hybrid"][index]["outcome"] == "ok" else "0")
            for doc in data.values()
        ))
    return summary


def run(base):
    old = json.loads((HERE / "delivery.json").read_text())["documents"]
    data = {}
    for row, bank, book, samples in documents(base):
        writer = Writer(row["text"], bank)
        message = samples["pair"][0]
        doc = {m: outcomes(row, writer, book, message, m) for m in ("hybrid", "joint")}
        assert old[row["id"]]["pair"]["hybrid"] == doc["hybrid"][0]
        data[row["id"]] = doc
        if len(data) % 10 == 0:
            print(len(data))
    summary = aggregate(data)
    print(summary)
    out = dict(summary=summary, documents=data)
    (HERE / "pair_delivery.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
