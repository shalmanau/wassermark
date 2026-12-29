"""S37-G frozen evaluation. Requires independent grades, local outputs and tokenizer."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from research.edited_orders.blind import write
from research.edited_orders.score import verdict
from wassermark import event_code as ec, event_extra as lex
from wassermark.event_reader import EventCosts
from wassermark.exercise_reader import CompleteExerciseReader as Old, ExerciseKey
from wassermark.prose_generate import vocabulary
from .blind import check, ids, PANELS
from .reader import OverflowReader, read, SHAPE
from .study import LABELS, LEVELS, summarize
from .tasks import HERE, TARGETS, cases, arrangement


def state(reader, rows, base, joined, case, level):
    before = reader.events.read(rows, alpha=level)
    after = read(reader.events, rows, alpha=level)
    old, new = base.decide(level), joined.decide(level)
    assert not old.detected or old == new
    assert not before.detected or before == after
    return dict(zip(LABELS, [verdict(h, case) for h in (before, after, old, new)], strict=True))


def exact_interval(k, n):
    return [float(x) for x in binomtest(k, n).proportion_ci(confidence_level=.95)]


def paired(rows, old, new, level):
    pairs = [tuple(row["states"][str(level)][h] == "correct" for h in (old, new))
             for row in rows]
    a, b = pairs.count((False, True)), pairs.count((True, False))
    p = float(binomtest(a, a+b).pvalue) if a+b else 1.
    return dict(gain=a, loss=b, paired_p=p, adjusted=min(1., p*2))


def quality(rows):
    blind = [r for r in rows if r["grade"]]
    return dict(n=len(blind), orders=sum(r["grade"][0]=="1" for r in blind),
                lesson=sum(r["grade"][1]=="1" for r in blind),
                language=sum(r["grade"][2]=="1" for r in blind),
                task=sum(r["grade"][::2]=="11" for r in blind),
                full=sum(r["grade"]=="111" for r in blind),
                delivered_task=sum(r["states"]["0.001"]["R10c+S37"] == "correct"
                                   and r["grade"][::2]=="11" for r in blind),
                delivered_full=sum(r["states"]["0.001"]["R10c+S37"] == "correct"
                                   and r["grade"]=="111" for r in blind))


def compare(rows, level):
    m = [r for r in rows if r["marked"]]
    c = [r for r in rows if not r["marked"]]
    assert (len(m), len(c)) == (60, 20)
    details = {}
    for detector in LABELS:
        def outcome(row):
            return row["states"][str(level)][detector]
        good = sum(outcome(x)=="correct" for x in m)
        fp = sum(outcome(x)=="fp" for x in c)
        details[detector] = dict(correct=good, ci=exact_interval(good, len(m)),
                    exact_and_read=sum(x["exact"] and outcome(x)=="correct" for x in m),
                    wrong=sum(outcome(x)=="wrong" for x in m), fp=fp, fp_ci=exact_interval(fp, len(c)),
                    by_bits={b: dict(Counter(outcome(x) for x in m if x["bits"]==b))
                             for b in (0, 8, 16)})
    full_pair = paired(m, "R10c", "R10c+S37", level)
    event_pair = paired(m, "S26b", "S37", level)
    target = details["R10c+S37"]
    verified = (all(details[d]["correct"]>=48 and details[d]["wrong"]==0 and details[d]["fp"]==0
                    for d in ("S37", "R10c+S37")) and target["exact_and_read"]>=42
                and full_pair["adjusted"]<=.05 and full_pair["gain"]>full_pair["loss"])
    return dict(details=details, test_full=full_pair, test_event=event_pair,
                primary_criteria=bool(verified))


def analyze(run, output, tokenizer, grades):
    assert set(grades) == {j for panel in PANELS for j in ids(panel)}
    lookup = arrangement()
    records = []
    for case in cases():
        reader = OverflowReader(tokenizer, ExerciseKey.demo(case["seed"]))
        for target in TARGETS:
            idx = lookup[case["i"], target]
            resp = output[idx]
            doc = resp["text"]
            rows = lex.extract(doc)
            core = Counter(case["original"])
            adds = Counter(case["new"])
            obs = Counter(rows)
            tic = time.process_time_ns()
            base = Old.evaluate(reader, doc)
            joint = reader._after(doc, base)
            us = (time.process_time_ns() - tic)/1000
            states = {str(t): state(reader, rows, base, joint, case, t) for t in LEVELS}
            actual = read(reader.events, rows)
            records.append(dict(id=idx, case=case["i"], marked=case["marked"], bits=case["bits"],
                target=target, states=states, shape=ec.shape(rows), route=type(base.costs).__name__,
                orders_route=isinstance(base.costs, EventCosts), exact=obs==core+adds,
                core=sum((obs & core).values()), added=sum((obs & adds).values()),
                extra=sum((obs-(core+adds)).values()), reason=actual.reason,
                price=actual.p, p_joint=joint.decide(.001).p, grade=grades.get(idx),
                capped=resp["capped"], cpu_us=us))
    report = {}
    for target in TARGETS:
        rows = [r for r in records if r["target"] == target]
        marked = [r for r in rows if r["marked"]]
        qa, qm = quality(rows), quality(marked)
        assert qa["n"] == 16 and qm["n"] == 12
        summary = {str(level): compare(rows, level) for level in LEVELS}
        report[target] = dict(levels=summary, quality=qa, quality_marked=qm, editor_passed=qa["task"]>=12,
                profiles=Counter(str(r["shape"]) for r in marked),
                shape4=sum(r["shape"]==SHAPE for r in marked),
                orders_route=sum(r["orders_route"] for r in marked), exact=sum(r["exact"] for r in marked),
                got_core=Counter(r["core"] for r in marked), got_new=Counter(r["added"] for r in marked),
                both_pairs=sum(r["core"]==r["added"]==2 for r in marked),
                unexpected=sum(r["extra"]>0 for r in marked), capped=sum(r["capped"] for r in rows),
                timing=summarize([r["cpu_us"] for r in rows]))
    passed = all(d["levels"]["0.001"]["primary_criteria"] for d in report.values())
    editor = all(d["editor_passed"] for d in report.values())
    return dict(passed=passed, editor_passed=editor, summary=report, records=records)


def main():
    parser = ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    grades = {int(i): val for i, val in json.loads((HERE/"ratings.json").read_bytes()).items()}
    assert len(grades) == 32 and all(len(v)==3 and set(v) <= {"1", "0"} for v in grades.values())
    run, output, _ = check(args.root)
    result = analyze(run, output, vocabulary(args.tokenizer), grades)
    write(HERE/"run.json", json.dumps(run, indent=2)+"\n")
    write(HERE/"outputs.jsonl", "".join(json.dumps(output[i], ensure_ascii=False)+"\n"
                                          for i in range(160)))
    (HERE/"external.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for lang, r in result["summary"].items():
        main = r["levels"]["0.001"]
        print(lang, {k: v["correct"] for k, v in main["details"].items()},
              "exact", r["exact"], "editor", r["quality"], "paired", main["test_full"])
    print("detector", result["passed"], "editor", result["editor_passed"])


if __name__ == "__main__":
    main()
