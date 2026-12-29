"""S27. Score every public story after freezing the masked ratings."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import process_time_ns

import numpy as np
from scipy.stats import binomtest

from wassermark.event_extra import extract
from wassermark.event_code import shape
from . import blind
from .workload import ARMS, HERE, MODELS, TASKS, events, input_facts, reader, specification


def write(name, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    blind.safe_write(HERE/name, text)


def freeze_data(root: Path, models: Path, folder: Path):
    """Audit the original GPU records and publish only a whitelist of fields."""
    grades = json.loads((HERE/"ratings.json").read_bytes())
    if {int(k):v for k,v in grades.items()} != blind.ratings(folder):
        raise ValueError("Original masked ratings changed")
    rows, run = blind.raw(root, models)
    for i in range(len(TASKS)):
        packet = folder/blind.REVIEWERS[i//4]/f"{i+1:02}.txt"
        if packet.read_text() != blind.question(rows, i):
            raise ValueError("Inconsistent masked packet")
    selection = ("source","model","arm","text","prompt_tokens","tokens",
                 "capped","incomplete_utf8","seconds","forwards")
    answers = [{k:row[k] for k in selection} for row in rows.values()]
    fields = ("experiment","data","counts","python","torch","transformers","numpy",
              "temp","top","threshold","subblock","limit","dtype")
    meta = {k:run[k] for k in fields}
    meta["models"] = {}
    for model in MODELS:
        details = run["models"][model]
        if details["name"] != blind.WEIGHTS[model] or details["n"] != 36:
            raise ValueError("Unexpected model or incomplete run")
        visible = ("name","revision","weights","parameters","n","forwards")
        info = {k:details[k] for k in visible}
        info["devices"] = [{k:d[k] for k in ("name","peak","reserved")}
                           for d in details["devices"]]
        meta["models"][model] = info
    write("answers.json", answers)
    write("run.json", meta)


def words(text):
    return re.findall(r"[^\W\d_]+", text.casefold())


def copied8(text, background):
    def chunks(raw):
        tokens = words(raw)
        return {tuple(tokens[i:i+8]) for i in range(len(tokens)-7)}
    return bool(chunks(text) & chunks(background))


def classify(hit, target, n, plain):
    if plain:
        return "false_positive" if hit.detected else "negative"
    if not hit.detected:
        return "refusal"
    if (hit.size == n and hit.bits == 8*len(target or b"") and hit.data == target):
        return "correct"
    return "wrong"


def read_answer(r, grade, detector):
    """Neither expected facts nor message size enter either detection call."""
    i, a, text = r["source"], r["arm"], r["text"]
    parsed = extract(text)
    main = detector.detect(text, alpha=.001)
    secondary = detector.detect(text, alpha=.01)
    n, data, _ = specification(i)
    actual, wanted = Counter(parsed), Counter(events(i,a))
    code = classify(main, data, n, a=="plain")
    code1 = classify(secondary, data, n, a=="plain")
    details = dict(source=i, model=r["model"], arm=a, group=8*len(data or b""),
                   grade=grade, strict=grade=="11111", words=len(words(text)),
                   copied=copied8(text, input_facts(i,a)), observed=shape(parsed),
                   all_triples=wanted<=actual, exact_table=wanted==actual,
                   full_rows=(actual&wanted).total(), extra_rows=(actual-wanted).total(),
                   outcome=code, reason=main.reason, p=main.p, outcome_1pct=code1,
                   joint=(grade=="11111" and code=="correct") if a!="plain" else None)
    if code == "wrong" or code == "false_positive":
        details.update(returned_n=main.size, returned_bits=main.bits, returned_value=main.value)
    return details


def cp(k, n):
    ci = binomtest(k,n).proportion_ci(confidence_level=.95,method="exact")
    return [ci.low, ci.high]


def summarize(rows, original):
    n = len(rows)
    plain = rows[0]["arm"] == "plain"
    assert all((r["arm"]=="plain")==plain for r in rows) and len(original)==n
    result = dict(n=n, strict=sum(r["strict"] for r in rows),
                  criteria=[sum(int(r["grade"][j]) for r in rows) for j in range(5)],
                  copied=sum(r["copied"] for r in rows),
                  all_triples=sum(r["all_triples"] for r in rows),
                  exact_table=sum(r["exact_table"] for r in rows),
                  outcome=dict(Counter(r["outcome"] for r in rows)),
                  outcome_1pct=dict(Counter(r["outcome_1pct"] for r in rows)))
    result["strict_ci"] = cp(result["strict"],n)
    if plain:
        result["fp_ci"] = cp(result["outcome"].get("false_positive",0),n)
    else:
        joint = sum(r["joint"] for r in rows)
        result.update(joint=joint, joint_ci=cp(joint,n),
                      correct_ci=cp(result["outcome"].get("correct",0),n))
    result["avg_words"] = sum(r["words"] for r in rows)/n
    result["capped"] = sum(r["capped"] for r in original)
    for k in ("seconds","tokens","prompt_tokens","forwards"):
        result["avg_"+k] = sum(r[k] for r in original)/n
    result["tokens_per_s"] = result["avg_tokens"]/result["avg_seconds"]
    return result


def compare(note, direct):
    assert set(note)==set(direct)
    gain = sum(note[i] and not direct[i] for i in note)
    loss = sum(direct[i] and not note[i] for i in note)
    p = binomtest(gain,gain+loss,p=.5,alternative="two-sided").pvalue if gain+loss else 1.
    return dict(note_only=gain,direct_only=loss,unadjusted=p,bonferroni=min(1.,p*2))


def gate(note, plain, splits):
    gates = dict(joint=note["joint"]>=9,
                 correct=note["outcome"].get("correct",0)>=11,
                 no_wrong=not note["outcome"].get("wrong",0),
                 subgroups=min(s["joint"] for s in splits)>=2,
                 quality=note["strict"] >= plain["strict"]-2)
    return dict(checks=gates, accepted=all(gates.values()))


def evaluate(answers, grades):
    labels = {(int(i),m,a):g for i, marks in grades.items()
              for (m,a),g in zip(blind.permutation(int(i)), marks, strict=True)}
    raw = {(r["source"],r["model"],r["arm"]):r for r in answers}
    required = {(i,m,a) for i in range(len(TASKS)) for m in MODELS for a in ARMS}
    if set(raw) != required or set(labels) != required or len(raw) != len(answers):
        raise ValueError("Omitted or duplicated output")
    if not all(re.fullmatch(r"[01]{5}",g) for g in labels.values()):
        raise ValueError("Malformed grade")
    detectors = {i:reader(i) for i in range(len(TASKS))}
    details = {k:read_answer(r, labels[k], detectors[k[0]]) for k,r in raw.items()}
    models = {}
    for m in MODELS:
        table, groups, joint = {}, {}, {}
        for a in ARMS:
            keys = [(i,m,a) for i in range(len(TASKS))]
            table[a] = summarize([details[k] for k in keys], [raw[k] for k in keys])
            joint[a] = {k[0]:details[k]["joint"] for k in keys}
            groups[a] = {}
            for bits in (0,16,32):
                portion = [k for k in keys if details[k]["group"]==bits]
                groups[a][str(bits)] = summarize([details[k] for k in portion],
                                                  [raw[k] for k in portion])
        models[m] = dict(table=table, by_bits=groups, comparison=compare(joint["note"],joint["direct"]),
                         **gate(table["note"],table["plain"],groups["note"].values()))
    return dict(passed=all(r["accepted"] for r in models.values()),
                models=models, outputs=list(details.values()))


def timing(answers, repeats=11):
    detectors = [reader(i) for i in range(len(TASKS))]
    by_model = {m:[] for m in MODELS}
    for r in answers:
        run = detectors[r["source"]].detect
        run(r["text"], alpha=.001)
        timings = []
        for _ in range(repeats):
            start = process_time_ns()
            run(r["text"], alpha=.001)
            timings.append((process_time_ns()-start)/1e6)
        by_model[r["model"]].append(float(np.median(timings)))
    return {m:dict(n=len(v), repeats=repeats, median_ms=float(np.median(v)),
                   p95_ms=float(np.quantile(v,.95)), max_ms=max(v)) for m,v in by_model.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, nargs=3, metavar=("GPU_ROOT","MODELS","BLIND_FOLDER"))
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.export:
        freeze_data(*args.export)
    answers = json.loads((HERE/"answers.json").read_bytes())
    grades = json.loads((HERE/"ratings.json").read_bytes())
    result = evaluate(answers, grades)
    write("evaluation.json",result)
    for m, info in result["models"].items():
        print(m,info["checks"],info["comparison"])
        for name, summary in info["table"].items():
            print(name,summary["outcome"],summary["strict"],summary.get("joint"))
    if args.timing:
        print(json.dumps(timing(answers),indent=2))


if __name__ == "__main__":
    main()
