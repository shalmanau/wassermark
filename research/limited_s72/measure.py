"""Score finished S72-D controls, independently of surface realization."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from research.evidence_s72.channel import RULES, LEVELS, Evidence
from research.evidence_s72.text import Search
from . import clauses as c
from .study import describe, inputs, grades, jobs, json_read, json_save, realize, JUDGES


def validate(rows, tok, arms):
    task_list = jobs()
    expected = {f"{arm}-{job['id']}" for arm in arms for job in task_list}
    if set(rows) != expected:
        raise ValueError("Unexpected rows")
    for tag, row in rows.items():
        key = f"{row['arm']}-{row['id']}"
        job = task_list[row["id"]-1]
        if tag != key or job["plan"] != row["plan"] or row["seconds"] < 0:
            raise ValueError("Assignment changed")
        facts = inputs(job)
        if row["arm"] == "B3":
            text = c.emit(c.make(facts,tok), c.select(c.make(facts,tok), row["scores"]))
        else:
            text = realize(facts, row["arm"], tok)
        observed = describe(facts, row["arm"], text, tok)
        if any(row[k] != v for k,v in observed.items()):
            raise ValueError("Text or diagnostics changed")
    return task_list


def observations(rows, tasks, models):
    from research.evidence_s72.assess import decode, edit
    out = {}
    for method in ("lexical", "cosine"):
        reader = Search(c.DATA["extra"], models if method == "cosine" else None)
        observations = {}
        for tag, row in rows.items():
            task = tasks[row["id"]-1]
            obs = {}
            for name, text in (("clean", row["text"]), ("edit", edit(row["text"]))):
                start = perf_counter()
                f = reader.evidence(text)
                values = decode(task, f)
                ms = (perf_counter()-start)*1000
                obs[name] = dict(scores=f.scores, top=sorted(f.top), values=values, ms=ms)
            observations[tag] = obs
        out[method] = dict(load_s=reader.load_s, index_s=reader.index_s, rows=observations)
    return out


def accepted(g):
    return g["grade"] == "1111" and not g["context"] and not g["missing"]


def summarize(rows, obs, quality, tasks):
    from research.evidence_s72.assess import decode
    out = {}
    if set(quality) != set(JUDGES):
        raise ValueError("Not all judges present")
    for arm in sorted({r["arm"] for r in rows.values()}):
        tags = [k for k in rows if rows[k]["arm"]==arm]
        a = {name:[rows[k][name] for k in tags]
             for name in ("words", "bpe", "sentences", "repeated", "joins", "seconds")}
        a["choices"] = [rows[k]["choices"] for k in tags] if arm in ("B2","B3") else [0]*len(tags)
        a["eligible_joins"] = [rows[k]["eligible_joins"] for k in tags] if arm in ("B2","B3") else [0]*len(tags)
        q = {k:[v["ratings"][k] for v in quality.values()] for k in tags
             if all(k in v["ratings"] for v in quality.values())}
        a["passes"] = [sum(map(accepted, q[k])) for k in q]
        a["flow"] = [median(g["flow"] for g in q[k]) for k in q]
        a["context"] = [sum(bool(g["context"]) for g in q[k]) for k in q]
        a["missing"] = [sum(bool(g["missing"]) for g in q[k]) for k in q]
        a["bits"] = [[sum(g["grade"][i]=="1" for g in q[k]) for i in range(4)] for k in q]
        for algorithm, packet in obs.items():
            cells = {}
            if set(packet["rows"]) != set(rows):
                raise ValueError("Scores missing")
            data = packet["rows"]
            for variant in ("clean", "edit"):
                for k in tags:
                    result = data[k][variant]
                    f = Evidence.build(result["scores"])
                    job = tasks[rows[k]["id"]-1]
                    if (decode(job, f) != result["values"] or sorted(f.top) != result["top"]):
                        raise ValueError((k, "Conflicting scores"))
                for factor in LEVELS:
                    for rule in RULES:
                        answers = [data[k][variant]["values"][str(factor)][rule] for k in tags]
                        matches = [z==tasks[rows[k]["id"]-1]["index"]
                                   for k,z in zip(tags, answers, strict=True)]
                        cells[f"{factor}/{rule}/{variant}"] = dict(
                            ok=sum(matches), wrong=len(tags)-answers.count(None)-sum(matches),
                            refused=answers.count(None), answers=answers,
                            full=sum(ok and sum(map(accepted, q[k]))>=2
                                     for k,ok in zip(tags,matches,strict=True)) if q else None)
            a[algorithm] = cells
        out[arm] = a
    return out


def gate(data):
    a = data["B2"]
    head = a["cosine"]["100/hard/clean"]
    return dict(variable=sum(x>=2 for x in a["choices"])>=4,
                conjunctions=sum(x>0 for x in a["eligible_joins"])>=2,
                quality=sum(x>=2 for x in a["passes"])>=4,
                reading=head["ok"]>=5 and head["wrong"]==0,
                room=sum(x<2 for x in a["flow"])>=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("stage",choices=("measure","finish"))
    p.add_argument("--models",type=Path)
    p.add_argument("--fast",action="store_true")
    args = p.parse_args()
    base = args.folder
    tok = c.tokenizer(args.tokenizer)
    arms = ("B2", "B3") if args.fast else ("B0", "B1", "B2")
    rows = json_read(base / "controls.json")
    tasks = validate(rows, tok, arms)
    del tok
    if args.stage=="measure":
        if args.models is None:
            raise ValueError("Local encoders required")
        obs = observations(rows, tasks, args.models)
        json_save(base / "observations.json", obs)
        print("observations",len(rows))
    else:
        obs = json_read(base / "observations.json")
        ratings = grades(rows, base / "blind", arms=("B2","B3") if args.fast else ("B0","B2"))
        summary = summarize(rows, obs, ratings, tasks)
        json_save(base / "judges.json", ratings)
        json_save(base / "summary.json", summary)
        for arm, a in summary.items():
            print(arm, "passes", a["passes"], "flow", a["flow"], "read", a["cosine"]["100/hard/clean"])
        print(gate(summary))


if __name__=="__main__":
    main()
