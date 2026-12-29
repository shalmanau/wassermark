"""Read the two locked grades and compute all predeclared S39 outcomes."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import sys

from research.word_boundary.score import Readers, LEVELS
from research.word_boundary.workload import KEYS, ARMS
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .blind import HERE, ORIGINAL, roles, originals

RULES = {"tracks": "rim1", "clockmark": "clockmark", "kgw": "kgw"}


def distance(first, second):
    """Unit-cost Levenshtein on entire normalized words. O(min(m, n)) space."""
    if len(first) < len(second):
        first, second = second, first
    prev = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        row = [i]
        for j, b in enumerate(second, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + (a != b)))
        prev = row
    return prev[-1]


def index(data):
    items = {(d["source"], d["arm"]): d for d in data}
    assert len(items) == len(data) == 48
    return items


def checks(tokenizer):
    tok = vocabulary(tokenizer)
    readers = {k: Readers(tok, k) for k in KEYS}
    src = originals()
    old = index(json.loads((ORIGINAL / "results.json").read_bytes())["records"])
    final = index(json.loads((HERE / "edited.json").read_bytes()))
    grades = index(json.loads((HERE / "ratings.json").read_bytes()))
    output = []
    assert src.keys() == old.keys() == final.keys() == grades.keys()
    for item in sorted(old):
        i, arm = item
        raw, previous, revised, rating = src[item], old[item], final[item], grades[item]
        assert roles(i) == (revised["original_reviewer"], revised["editor"], rating["reviewer"])
        assert rating["reviewer"] == revised["reviewer"]
        txt = revised["text"]
        before, after = words(raw), words(txt)
        d = distance(before, after)
        kind = None if d != 1 else {-1: "deletion", 0: "substitution", 1: "insertion"}[len(after) - len(before)]
        r = readers[previous["key"]]
        ids = r.ids(txt)
        values = {}
        for rule in (RULES.values() if arm == "plain" else (RULES[arm],)):
            p = previous["scores"][rule]["clean"]
            if rule == "kgw":
                q = r.kgw.detect(ids)["pairs"]
            elif rule == "clockmark":
                q = r.clock.detect(ids)["direction"]
            else:
                engine = r.tracks[rule]
                cert = engine.certify(raw)
                assert p == cert.clean
                q = engine.detect(txt)
                if d == 0:
                    assert p == q
                if kind:
                    assert q <= getattr(cert, kind) <= cert.worst
            if raw == txt:
                assert p == q
            values[rule] = dict(before=p, after=q)
            if rule == "rim1":
                values[rule].update(worst=cert.worst, after_worst=engine.certify(txt).worst,
                                    operation_bound=getattr(cert, kind) if kind else None)
        output.append(dict(source=i, arm=arm, key=previous["key"], scores=values,
                           changed=(raw.rstrip("\n") != txt.rstrip("\n")), distance=d,
                           kind=kind, words_before=len(before), words_after=len(after),
                           old=previous["grade"], new=rating["grade"]))
    return output


def transitions(pairs):
    counts = Counter(str(int(a)) + str(int(b)) for a, b in pairs)
    return {k: counts[k] for k in ("00", "01", "10", "11")}


def quality(rows):
    result = {"n": len(rows)}
    for side in ("old", "new"):
        grades = [r[side] for r in rows]
        result[side] = dict(F=sum(g[0] == "1" for g in grades), L=sum(g[1] == "1" for g in grades),
                            Q=grades.count("11"))
    result["Q_transitions"] = transitions((r["old"] == "11", r["new"] == "11") for r in rows)
    d = sorted(r["distance"] for r in rows)
    result["word_edits"] = dict(zero=d.count(0), one=d.count(1),
                                median=statistics.median(d) if d else None, maximum=max(d, default=None))
    return result


def signals(rows, rule, level, table):
    prior, now, joint_prior, joint_now = [], [], [], []
    certified = {"before": 0, "after": 0, "one_word": 0, "lost_one_word": 0}
    for r in rows:
        def passes(p):
            return p <= level and (table is None or p < table[r["key"], rule, level])
        pair = r["scores"][rule]
        x, y = passes(pair["before"]), passes(pair["after"])
        prior.append(x)
        now.append(y)
        joint_prior.append(x and r["old"] == "11")
        joint_now.append(y and r["new"] == "11")
        if rule == "rim1":
            certified["before"] += int(passes(pair["worst"]))
            certified["after"] += int(passes(pair["after_worst"]))
            if r["distance"] == 1 and passes(pair["worst"]):
                certified["one_word"] += 1
                certified["lost_one_word"] += int(not y)
    assert not certified["lost_one_word"]
    result = dict(n=len(rows), D=sum(prior), D_new=sum(now),
                  transitions=transitions(zip(prior, now, strict=True)))
    if rule == "rim1":
        result["cert"] = certified
    if all(r["arm"] != "plain" for r in rows):
        result.update(QD=sum(joint_prior), QD_new=sum(joint_now),
                      QD_transitions=transitions(zip(joint_prior, joint_now, strict=True)))
    return result


def summary(data):
    records = json.loads((HERE.parent / "word_controls/results.json").read_bytes())["records"]
    limits = {(r["key"], r["method"], r["level"]): r["cutoff"] for r in records if r["lang"] == "ru"}
    assert len(limits) == len(KEYS) * len(RULES) * len(LEVELS)
    result = {}
    for arm in (*ARMS, "total"):
        group = [r for r in data if arm in ("total", r["arm"])]
        result[arm] = {}
        for label, chosen in (("all", group), ("changed", [r for r in group if r["changed"]]),
                              ("unchanged", [r for r in group if not r["changed"]])):
            sub = {"quality": quality(chosen)}
            if arm != "total":
                for rule in (RULES.values() if arm == "plain" else (RULES[arm],)):
                    sub[rule] = {
                        name: {str(a): signals(chosen, rule, a, table) for a in LEVELS}
                        for name, table in (("nominal", None), ("calibrated", limits))
                    }
            result[arm][label] = sub
    s, c = [result["tracks"][scope]["rim1"]["nominal"]["0.01"] for scope in ("all", "changed")]
    q = result["total"]["all"]["quality"]
    enough = s["D"] >= 6 and c["D"] >= 3
    passed = (s["QD_new"] >= 6 and 3*s["transitions"]["11"] >= 2*s["D"]
              and 2*c["transitions"]["11"] >= c["D"] and q["new"]["Q"] >= q["old"]["Q"])
    result["gate"] = ("pass" if passed else "fail") if enough else "insufficient"
    return result


def run(tokenizer):
    data = checks(tokenizer)
    result = summary(data)
    snapshot = dict(records=data, summary=result)
    (HERE/"results.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for arm in (*ARMS, "total"):
        for scope in ("all", "changed", "unchanged"):
            s = result[arm][scope]
            q = s["quality"]
            print(arm, scope, q["n"], q["old"], q["new"], q["word_edits"])
            if arm in RULES and q["n"]:
                print("  nominal", s[RULES[arm]]["nominal"]["0.01"])
    print("gate", result["gate"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
