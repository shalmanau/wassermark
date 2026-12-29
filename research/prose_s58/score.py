"""Reproduce the two independent blind question judgements after unmasking."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import pilot, question


def transfer(module, text, raw, shift, known):
    try:
        got = module.read(text, shift, known=known)
    except module.Refusal:
        return "refused"
    return "ok" if got == raw else "wrong"


def review(inputs, folder, module, get_shift):
    rows, counts = [], {}
    for reviewer in ("semantic", "diffusion"):
        packet = json.loads((folder/(reviewer+".json")).read_text())
        audit = json.loads((inputs/"blind"/reviewer/"grades.json").read_text())
        graded = {x["id"]: x for x in audit["grades"]}
        assert len(graded) == len(audit["grades"]) == len(packet)
        for r in packet:
            judgement = graded[r["id"]]
            assert len(judgement["grade"]) == 5 and not set(judgement["grade"])-set("01")
            correct = judgement["answer"] == r["answer"]
            language = judgement["grade"].startswith("1111") and correct
            accepted = language and not judgement["added"]
            n = r["doc"].split("-")[-1]
            diversity = audit["diversity"]["AB"[int(n)-1]]
            raw = r["raw"].encode()
            s = get_shift(r["seed"])
            rewrite = judgement.get("rewrite", "")
            outcome = dict(doc=r["doc"], reviewer=reviewer, seed=r["seed"], raw=r["raw"],
                           id=r["id"], text=r["question"], answer=r["answer"],
                           judged=judgement["answer"], score=judgement["grade"],
                           added=judgement["added"], accepted=accepted,
                           diversity=diversity, rewrite=rewrite)
            for known, kind in ((False, "strict"), (True, "known")):
                if transfer(module, r["source"] + " " + r["question"], raw, s, known) != "ok":
                    outcome[kind] = "unavailable"
                else:
                    outcome[kind] = transfer(module, r["source"]+" "+rewrite, raw, s, known)
            rows.append(outcome)
    for doc in sorted({r["doc"] for r in rows}) + ["primary", "all"]:
        subset = [r for r in rows if r["doc"] == doc or doc == "all"
                  or (doc == "primary" and r["doc"] != "semantic-2")]
        counts[doc] = dict(n=len(subset), distinct=len(set(r["text"] for r in subset)),
                           scores=[sum(int(r["score"][j]) for r in subset) for j in range(5)],
                           right=sum(r["answer"] == r["judged"] for r in subset),
                           added=sum(r["added"] for r in subset),
                           accepted=sum(r["accepted"] for r in subset),
                           strict=Counter(r["strict"] for r in subset),
                           known=Counter(r["known"] for r in subset))
    return dict(counts=counts, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        pilot.blind(args.input, Path(work))
        data = review(args.input, Path(work), question, pilot.shift)
        pilot.dump(args.output, data)
        print(json.dumps(data["counts"], ensure_ascii=False))
