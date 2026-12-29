"""S40 on the immutable S37-G translations, abstaining outside the chosen route."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

from research.edited_orders.score import verdict
from wassermark import event_code as ec, event_extra as lex
from wassermark.exercise_reader import CompleteExerciseReader as Old, ExerciseKey
from wassermark.prose_generate import vocabulary

from .reader import OverflowReader
from .strict import strict
from .study import HERE, LEVELS
from .tasks import TARGETS, cases, arrangement


MODEL_SHA = "504b8a8508c8b95701d95df1c24526f1a36951c45f35af26d214ea111e35ab01"
REFERENCE_SHA = "3d8acfd84a4b8de98a22fe2dc32d219d76d4ccc6a6ddc1e7367cd806e07c389f"
INACTIVE = ("unsupported-form","incompatible-length","no-event-route","insufficient-budget")
CLASH = ("two-orders","channels-disagree")
MODES = ("S40","S40+")


def load():
    buf = (HERE/"outputs.jsonl").read_bytes()
    ref = (HERE/"external.json").read_bytes()
    if hashlib.sha256(buf).hexdigest() != MODEL_SHA or hashlib.sha256(ref).hexdigest() != REFERENCE_SHA:
        raise ValueError("S37-G inputs do not match")
    outputs = {row["id"]: row["text"] for row in map(json.loads, buf.splitlines())}
    reference = {row["id"]: row for row in json.loads(ref)["records"]}
    assert sorted(outputs) == sorted(reference) == list(range(160))
    return outputs, reference


def check(old, before, now, case, rows):
    active = now.reason not in INACTIVE
    if not active:
        assert not now.result.detected
    if old.detected and now.result.detected:
        assert (now.result.bits, now.result.value) == (old.bits, old.value)
    if now.reason in CLASH:
        assert not now.result.detected
    # Ground truth enters only after every candidate reader has returned.
    true_rows = Counter(case["original"])
    protected = (case["marked"] and active and ec.shape(rows)[2] == 4 and
                 true_rows <= Counter(rows))
    answer = verdict(now.result,case)
    if protected:
        assert answer == "correct" or now.reason in CLASH
    return dict(active=active, protected=protected, reason=now.reason,
                state=answer, before=verdict(before,case), prior=verdict(old,case))


def analyze(tokenizer):
    outputs, refs = load()
    lookup = arrangement()
    records = []
    for case in cases():
        reader = OverflowReader(tokenizer,ExerciseKey.demo(case["seed"]))
        for lang in TARGETS:
            i = lookup[case["i"],lang]
            doc, ref = outputs[i], refs[i]
            rows = lex.extract(doc)
            base = Old.evaluate(reader,doc)
            extended = reader._after(doc,base)
            assert ec.shape(rows) == tuple(ref["shape"])
            status = {}
            for level in LEVELS:
                old, before = base.decide(level), extended.decide(level)
                levels = {}
                for mode in MODES:
                    now = strict(reader,doc,alpha=level,plus=mode=="S40+")
                    z = check(old,before,now,case,rows)
                    assert z["before"] == ref["states"][str(level)]["R10c+S37"]
                    assert z["prior"] == ref["states"][str(level)]["R10c"]
                    levels[mode] = z
                status[str(level)] = levels
            records.append(dict(id=i,case=case["i"],target=lang,marked=case["marked"],exact=ref["exact"],
                                status=status))
    return sorted(records,key=lambda item:item["id"])


def report(rows,level,mode):
    selected = [dict(row["status"][str(level)][mode],exact=row["exact"]) for row in rows]
    active = [r for r in selected if r["active"]]
    valid = [r for r in selected if r["protected"]]
    return dict(n=len(selected),active=len(active),protected=len(valid),
                status=Counter(r["state"] for r in selected),
                prior_extended=Counter(r["before"] for r in selected),
                reasons=Counter(r["reason"] for r in selected),
                protected_status=Counter(r["state"] for r in valid),
                active_status=Counter(r["state"] for r in active),
                exact_and_read=sum(r["exact"] and r["state"]=="correct" for r in selected),
                retained=sum(r["before"]==r["state"]=="correct" for r in selected),
                new=sum(r["before"]!="correct" and r["state"]=="correct" for r in selected),
                lost_inside=sum(r["before"]=="correct" and r["state"]!="correct" for r in active),
                lost_outside=sum(r["before"]=="correct" and not r["active"] for r in selected))


def study(rows):
    by_level = {}
    for level in LEVELS:
        by_level[str(level)] = {
            mode: {lang: {
                label: report([r for r in rows if r["target"]==lang and r["marked"]==marked],level,mode)
                for marked,label in ((True,"marked"),(False,"control"))
            } for lang in TARGETS} for mode in MODES
        }
    return by_level


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    opt = parser.parse_args()
    results = analyze(vocabulary(opt.tokenizer))
    table = study(results)
    equal = all(r["status"]["0.001"]==r["status"]["0.01"] for r in results)
    print("Both thresholds agree", equal)
    for mode, langs in table["0.001"].items():
        for lang, r in langs.items():
            print(mode,lang,r["marked"],r["control"]["active"],r["control"]["status"])
    (HERE/"strict_replay.json").write_text(json.dumps(
        dict(same_at_both_thresholds=equal,summary=table,
             record_order=[[level, mode] for level in LEVELS for mode in MODES],
             outcome_fields=["state","reason","protected"],
             records=[dict(id=r["id"], outcomes=[
                 [x["state"],x["reason"],x["protected"]] for level in LEVELS
                 for x in r["status"][str(level)].values()
             ]) for r in results]), separators=(",",":"),allow_nan=False)+"\n")
