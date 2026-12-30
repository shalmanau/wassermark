"""Combine frozen S122 review labels and the exact local-editor baseline."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path

from wassermark.meaning_editor import _LOCKED
from wassermark.meaning_text import Edit, apply
from .data import documents, dump, metrics, previous

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def judged(pairs, grading, docs):
    grades = read(grading)
    result = defaultdict(list)
    for row in read(pairs)["records"]:
        key = row["doc"]
        i = len(result[key])
        e = Edit(**row["edit"])
        locked = any(m.start()<e.end and e.start<m.end() for m in _LOCKED.finditer(docs[key].text))
        result[key].append(dict(row, grade=grades[key][i]&7, repair=bool(grades[key][i]&8),
                                locked=locked, proposal=e))
    if {k:len(v) for k,v in result.items()} != {k:len(v) for k,v in grades.items() if v}:
        raise ValueError(f"{grading} does not match {pairs}")
    return result


def summarize(doc, base, rows, *, exhaust=False):
    old_n, old_count, old_bits = metrics(doc.text,base)
    base_values = {apply(doc.text,[e]) for e in base}
    free = [row for row in rows if not row["locked"] and (exhaust or row["grade"]==7)]
    variants = [row["proposal"] for row in free]
    _, cnt, bits = metrics(doc.text,base + variants)
    _, own, _ = metrics(doc.text,variants)
    alt_values = {apply(doc.text,[e]) for e in variants}
    return dict(words=doc.words, baseline=old_n, places=old_count, bits=old_bits,
                candidates=len(rows), risks=sum(row["grade"] < 4 for row in rows),
                grammar=sum(bool(row["grade"] & 2) for row in rows),
                natural=sum(bool(row["grade"] & 1) for row in rows),
                approved=sum(row["grade"]==7 for row in rows),
                locked=sum(row["locked"] for row in rows),
                new=len(alt_values-base_values), own=own, gain=cnt-old_count, gainbits=bits-old_bits)


def totals(rows):
    counter = Counter()
    for r in rows:
        counter.update(r)
    result = {key:round(value,5) for key,value in counter.items()}
    for key in ("approved","new","gain","gainbits"):
        result[key+"_per100"] = round(counter[key]*100/counter["words"],4)
    return result


def run(inputs, baseline, pairs, report):
    docs = {d.name:d for d in documents(inputs)}
    prev = read(baseline)
    baselines = {k:previous(d,prev) for k,d in docs.items()}
    sources = {}
    all_rows = defaultdict(list)
    for name,pair,grades in pairs:
        rows = judged(pair,grades,docs)
        for k,r in rows.items():
            all_rows[k] += r
        sources[name] = rows
    if len(sources) > 1:
        sources["joint"] = all_rows
    results = {}
    for branch, values in sources.items():
        modes = {"reviewed":lambda r:True, "stable":lambda r:r["stable"]}
        if branch=="det":
            modes["head"] = lambda r:r["compatible"]
            modes["leaf"] = lambda r:r["stable"] and not r["deps"]
            modes["local"] = lambda r:r["stable"] and not r["deps"] and r["gap"]<=2
        if branch=="paradigm":
            modes["both"] = lambda r:min(r["counts"])>0
            modes["stable-both"] = lambda r:r["stable"] and min(r["counts"])>0
        if branch=="government":
            modes.update({
                "head":lambda r:r["matched"],
                "direct":lambda r:r["profile"]["direct"]>0,
                "both":lambda r:min(r["profile"]["direct"],r["profile"]["base"])>0,
                "cross":lambda r:min(r["profile"]["cross_h"],r["profile"]["cross_d"])>0,
                "double":lambda r:min(r["profile"]["cross_h"],r["profile"]["cross_d"])>=2,
            })
        if branch=="mention":
            modes.update({
                "head":lambda r:r["matched"],
                "unique":lambda r:r["stable"] and not r["competitive"],
                "parallel":lambda r:r["stable"] and not r["competitive"] and r["parallel"],
                "near":lambda r:r["stable"] and not r["competitive"] and r["gap"]<=3,
                "repeated":lambda r:r["stable"] and not r["competitive"] and r["attested"]>=2,
                "genitive":lambda r:r["edit"]["kind"]=="antecedent-gen",
                "adjective":lambda r:r["edit"]["kind"]=="antecedent-adj",
            })
        if branch=="dependency":
            modes.update({
                "head":lambda r:r["matched"],
                "both":lambda r:r["double"]>0,
                "two-neighbours":lambda r:r["novel"]>=2,
                "double-stable":lambda r:r["double"]>0 and r["stable"],
                "resources":lambda r:r["shared"]>=2 and r["stable"],
                "combined":lambda r:r["shared"]>=2 and r["stable"] and r["double"]>0,
                "fluent-risk":lambda r:r["grade"]==3,
            })
        if branch=="oblique":
            modes.update({
                "head":lambda r:r["matched"],
                "unique":lambda r:r["stable"] and r["unique"],
                "closest":lambda r:r["stable"] and r["nearest"],
                "subject":lambda r:r["stable"] and r["prior_subject"],
                "near":lambda r:r["stable"] and r["gap"]<=1 and r["distance"]<=30,
                "possessive":lambda r:r["edit"]["kind"]=="possessive",
            })
        block = {}
        for mode, accept in modes.items():
            subset = {k:[r for r in values[k] if accept(r)] for k in docs}
            by_doc = {k:summarize(doc,baselines[k],subset[k]) for k,doc in docs.items()}
            unconstrained = [summarize(doc,baselines[k],subset[k],exhaust=True) for k,doc in docs.items()]
            total = totals(by_doc.values())
            block[mode] = dict(total=total,
                               upper=totals(unconstrained),
                               dev=totals(by_doc[k] for k,doc in docs.items() if doc.domain=="dev"),
                               news=totals(by_doc[k] for k,doc in docs.items() if doc.domain=="news"))
            if mode=="reviewed":
                block[mode]["documents"] = by_doc
            print(branch,mode, {k:total[k] for k in ["candidates","risks","approved","locked","new","gain","gain_per100"]})
        results[branch] = block
    refs = {p.name:sha256(p.read_bytes()).hexdigest() for p in [baseline,*[p for _,p,_ in pairs]]}
    dump(report,dict(sha256=refs,results=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("report",type=Path)
    cli.add_argument("inputs",nargs="+",type=Path)
    cli.add_argument("--det",type=Path)
    cli.add_argument("--paradigm",type=Path)
    cli.add_argument("--government",type=Path)
    cli.add_argument("--mention",type=Path)
    cli.add_argument("--dependency",type=Path)
    cli.add_argument("--oblique",type=Path)
    opt = cli.parse_args()
    pairs = []
    if opt.det:
        pairs.append(("det",opt.det,HERE/"grades.json"))
    if opt.paradigm:
        pairs.append(("paradigm",opt.paradigm,HERE/"morph_grades.json"))
    if opt.government:
        pairs.append(("government",opt.government,HERE/"government_grades.json"))
    if opt.mention:
        pairs.append(("mention",opt.mention,HERE/"mention_grades.json"))
    if opt.dependency:
        pairs.append(("dependency",opt.dependency,HERE/"dependency_grades.json"))
    if opt.oblique:
        pairs.append(("oblique",opt.oblique,HERE/"oblique_grades.json"))
    if not pairs:
        cli.error("Supply candidate sets")
    run(opt.inputs,opt.baseline,pairs,opt.report)
