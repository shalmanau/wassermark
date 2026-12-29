"""S41 fixed replay of public normalization. No score-based fallback."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

from scipy.stats import binomtest

from research.edited_orders.score import verdict
from wassermark import event_extra as lex
from wassermark.exercise_reader import ExerciseKey
from wassermark.prose_generate import vocabulary

from .reader import OverflowReader, read
from .study import HERE, LEVELS
from .tasks import TARGETS, cases, arrangement
from .translit import normalize


MODEL_SHA = "504b8a8508c8b95701d95df1c24526f1a36951c45f35af26d214ea111e35ab01"
REFERENCE_SHA = "3d8acfd84a4b8de98a22fe2dc32d219d76d4ccc6a6ddc1e7367cd806e07c389f"
LINK, JOINT = "S37", "R10c+S37"


def archive():
    buf = (HERE/"outputs.jsonl").read_bytes()
    refs = (HERE/"external.json").read_bytes()
    if hashlib.sha256(buf).hexdigest() != MODEL_SHA or hashlib.sha256(refs).hexdigest() != REFERENCE_SHA:
        raise ValueError("S37-G inputs do not match frozen hashes")
    outputs = {row["id"]: row["text"] for row in map(json.loads, buf.splitlines())}
    reference = {row["id"]: row for row in json.loads(refs)["records"]}
    assert sorted(outputs) == sorted(reference) == list(range(160))
    return outputs, reference


def analyze(tokenizer):
    lookup = arrangement()
    responses, reference = archive()
    results = []
    for case in cases():
        reader = OverflowReader(tokenizer, ExerciseKey.demo(case["seed"]))
        for target in TARGETS:
            i = lookup[case["i"], target]
            raw, row = responses[i], reference[i]
            assert (case["i"], target, case["marked"]) == (row["case"], row["target"], row["marked"])
            core = Counter(case["original"])
            adds = Counter(case["new"])
            new = normalize(raw)
            status = {}
            prior_rows = lex.extract(raw)
            prior = reader.evaluate(raw)
            rows = lex.extract(new)
            revised = reader.evaluate(new)
            observed = Counter(rows)
            for level in LEVELS:
                old = row["states"][str(level)]
                assert verdict(prior.decide(level),case) == old[JOINT]
                assert verdict(read(reader.events,prior_rows,alpha=level),case) == old[LINK]
                status[str(level)] = {
                    LINK: [old[LINK], verdict(read(reader.events, rows, alpha=level),case)],
                    JOINT: [old[JOINT], verdict(revised.decide(level),case)],
                }
            results.append(dict(id=i, case=case["i"], target=target, marked=case["marked"],
                bits=case["bits"], blind=row["grade"] is not None, changed=raw!=new,
                core=[row["core"],sum((core&observed).values())],
                new=[row["added"],sum((adds&observed).values())],
                exact=[row["exact"],observed == core+adds],
                route=[row["route"],type(revised.costs).__name__], status=status))
    return sorted(results, key=lambda x:x["id"])


def sign_test(rows, alpha, detector):
    by_task = Counter()
    gain, loss = 0, 0
    before, after = Counter(), Counter()
    for r in rows:
        a, b = r["status"][str(alpha)][detector]
        before[a] += 1
        after[b] += 1
        if not r["marked"]:
            continue
        d = int(b=="correct") - int(a=="correct")
        gain += int(d > 0)
        loss += int(d < 0)
        by_task[r["case"]] += d
    pos = sum(t > 0 for t in by_task.values())
    neg = sum(t < 0 for t in by_task.values())
    p = float(binomtest(pos, pos+neg).pvalue) if pos+neg else 1.
    return dict(gain=gain, loss=loss, old=before, new=after, tasks=len(by_task),
                positive=pos, negative=neg, p=p)


def report(rows):
    levels = {str(a): {d: sign_test(rows, a, d) for d in (LINK, JOINT)} for a in LEVELS}
    def counts(values):
        return dict(n=len(values), restored=[sum(r["core"][t]==2 for r in values) for t in (0,1)],
                    added=[sum(r["new"][t]==2 for r in values) for t in (0,1)],
                    all4=[sum(r["exact"][t] for r in values) for t in (0,1)],
                    changed=sum(r["changed"] for r in values),
                    routes=sum(r["route"][0]!=r["route"][1] for r in values))
    return dict(levels=levels, full=counts(rows), marked=counts([r for r in rows if r["marked"]]))


def split(rows):
    blinded = [r for r in rows if r["blind"]]
    kept = [r for r in rows if not r["blind"]]
    main = [r for r in kept if r["id"] not in (140,141)]
    assert (len(main), len(kept), len(blinded)) == (126,128,32)
    return dict(main=main, outside_blind=kept, blind=blinded)


def study(tokenizer):
    rows = analyze(tokenizer)
    data = {}
    for key, chosen in split(rows).items():
        by_target = {lang: report([r for r in chosen if r["target"]==lang]) for lang in TARGETS}
        data[key] = dict(by_target, both=report(chosen))
    primary = data["main"]["both"]["levels"]["0.001"][JOINT]
    stress = json.loads((HERE/"translit_controls.json").read_bytes())
    passed = (primary["gain"] >= 3 and primary["loss"] == 0 and
              not primary["new"].get("fp") and not primary["new"].get("wrong") and
              primary["p"] <= .05 and not stress["excess"])
    return dict(passed=bool(passed), summary=data, records=rows)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    opt = parser.parse_args()
    res = study(vocabulary(opt.tokenizer))
    (HERE/"translit_results.json").write_text(json.dumps(res, indent=2, allow_nan=False)+"\n")
    for group, data in res["summary"].items():
        for label, item in data.items():
            print(group,label,item["marked"],item["levels"]["0.001"][JOINT])
    print("S41 passed",res["passed"])
