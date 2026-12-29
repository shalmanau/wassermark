from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import resource
from time import process_time

import torch

from research.rewrite_s78.source import docs, public_info, save
from .bilingual import Editor, HERE


def review_doc(editor, doc):
    t = process_time()
    rows, counts = [], Counter()
    for i, text in enumerate(doc["sentences"]):
        row = editor.analyze(text)
        rows.append(row)
        counts.update(row["counts"])
        if "skip" in row:
            counts["skip_" + row["skip"]] += 1
        for arm in "BHR":
            counts["sentences_" + arm] += int(row["counts"].get(arm, 0) > 0)
    detail = dict(**public_info(doc), counts=counts, cpu=process_time()-t)
    return dict(info=detail, sentences=rows)


def run(models, corpora, work):
    if work.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Keep the full proposals outside the repository")
    torch.set_num_threads(1)
    t = process_time()
    editor = Editor(models)
    report = dict(load_cpu=process_time()-t, cases=[])
    print("load", report["load_cpu"], flush=True)
    for i, doc in enumerate(docs(corpora)):
        result = review_doc(editor, doc)
        detail = result["info"]
        report["cases"].append(detail)
        save(work / (doc["doc"] + ".json"), result)
        print(doc["doc"], detail["counts"], detail["cpu"], flush=True)
        if i == 0 and (detail["counts"]["B"] < 3 or detail["cpu"] > 90):
            report["stop"] = "early"
            break
    report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["n"] = len(report["cases"])
    for arm in "BHR":
        report[arm] = sum(row["counts"][arm] for row in report["cases"])
    if "stop" not in report:
        report["stop"] = "review" if report["B"] >= 32 else "capacity"
    save(work / "screen.json", report)
    print(report["n"], report["stop"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "corpora", "work"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
