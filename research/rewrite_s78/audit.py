"""Private ranking checks, anonymized counts and preregistered review sampling."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import log2, prod
from pathlib import Path
from random import Random
import re
from statistics import median

from .batch import LETTERS, allowed_shape, gain
from .source import HERE, checksum, public_info, read, save

PEOPLE = ("methods","semantic","coordinator")
ARMS = ("P","G","PN","GN")
RUBRIC = """# Независимая проверка смысловой замены

До сдачи читать только этот файл и items.json. Для каждой пары обычных
русских предложений проверь изменение от src к alt без обращения к внешним
источникам или иным материалам. Внутри пары изменено одно строчное слово.
Ответы сохраняй рядом в grades.json, массив в исходном порядке вида

    [{"id": 1, "grade":"111", "note":""}]

Три цифры 0 или 1, в таком порядке.

1. Полностью сохранён смысл, включая участников, роли, время, отрицание,
   конкретность, степень уверенности, отношение автора и все ограничения.
   Правдоподобный другой объект или похожее событие не подходят.
2. Изменение не создаёт ошибки в грамматике, согласовании или управлении.
3. Замена уместна в сочетании с остальными словами и в данном контексте
   звучит как обычная естественная русская речь.

Не штрафуй за дефекты исходника, если подстановка их не усугубила.
В случае сомнения ставь 0 по спорному критерию. Для каждого нуля нужна
краткая причина по-русски в note. Не цитируй слова, имена и сведения из
текстов. Не пытайся угадать способ отбора.
"""


def verify_patch(src, alt, locations):
    def tokens(text):
        return [(m.start(),m.group()) for m in LETTERS.finditer(text)]
    x,y = tokens(src),tokens(alt)
    if len(x)!=len(y) or len(locations) not in (1,2):
        raise ValueError("Non-atomic change")
    edits = [(i,a,b) for (i,a),(_,b) in zip(x,y,strict=True) if a!=b]
    if [i for i,_,_ in edits] != locations:
        raise ValueError("Locations do not match")
    copy = src
    for i,a,b in reversed(edits):
        if not allowed_shape(a,b):
            raise ValueError("Unexpected surface")
        copy=copy[:i]+b+copy[i+len(a):]
    if copy!=alt:
        raise ValueError("Modified text outside permitted words")
    return edits


def verify_rows(rows,docs):
    source = {d["doc"]:d["sentences"] for d in docs}
    seen = set()
    for r in rows:
        key=(r["doc"],r["sentence"],r["alt"])
        if key in seen or source[r["doc"]][r["sentence"]] != r["src"]:
            raise ValueError("Duplicate or unknown sentence")
        seen.add(key)
        verify_patch(r["src"],r["alt"],r["locations"])
        if len(r["locations"])==1 and (r["p"]>0 or r["q"]>0 or r["g"]!=gain(r["p"],r["q"])):
            raise ValueError("Wrong scores")


def check_nli(rows, judged):
    valid = []
    for r,j in zip(rows,judged,strict=True):
        if any(j[k]!=r[k] for k in ("src","alt")):
            raise ValueError("NLI order or content changed")
        v=j.get("nli")
        if v is None or j.get("truncated",False) or v.get("truncated",False):
            valid.append(False)
            continue
        for direction in ("forward","backward"):
            g=v[direction]
            vals=[g[t] for t in ("entailment","neutral","contradiction")]
            if not all(0<=a<=1 for a in vals) or abs(1-sum(vals))>1e-4:
                raise ValueError("Invalid probabilities")
        e=min(v["forward"]["entailment"],v["backward"]["entailment"])
        z=max(v["forward"]["contradiction"],v["backward"]["contradiction"])
        if abs(e-v["entailment"])>1e-6 or abs(z-v["contradiction"])>1e-6:
            raise ValueError("Incorrect NLI reduction")
        valid.append(e>=0.90 and z<=0.03)
    return valid


def positions(rows):
    by=defaultdict(list)
    for i, r in enumerate(rows):
        if len(r["locations"])==1:
            by[r["doc"],r["sentence"],r["locations"][0]].append(i)
    for ids in by.values():
        sizes=set()
        for arm in ("P","G"):
            order=sorted(r for i in ids if (r:=rows[i]["ranks"].get(arm)) is not None)
            sizes.add(len(order))
            if not 1<=len(order)<=3 or order!=list(range(1,len(order)+1)):
                raise ValueError("Invalid ranks")
        if len(sizes)!=1:
            raise ValueError("Asymmetric top-k budget")
    return dict(by)


def leaders(rows,by,passing,arm):
    return {k:sorted((i for i in choices if arm[0] in rows[i]["ranks"]
                      and (len(arm)==1 or passing[i])),
                     key=lambda i:rows[i]["ranks"][arm[0]])
            for k,choices in by.items()}


def capacity(slots):
    # Upper bounds that ignore all interactions and detector collisions.
    counts=defaultdict(list)
    for (_,s,_), ids in slots.items():
        if ids:
            counts[s].append(len(ids))
    n1=n2=n=1
    for sizes in counts.values():
        double = (sum(sizes)**2 - sum(t*t for t in sizes))//2
        n1*=1+sum(sizes)
        n2*=1+sum(sizes)+double
        n*=prod(1+t for t in sizes)
    return dict(sites=sum(map(len,counts.values())), alternatives=sum(map(sum,counts.values())),
                bits_one=log2(n1),bits_two=log2(n2),bits_any=log2(n))


def pair_count(rows, by, passing, arm):
    rank1=leaders(rows,by,passing,arm[0])
    out=[]
    for i,r in enumerate(rows):
        if len(r["locations"])!=2 or arm[0] not in r["ranks"]:
            continue
        a,b=[rank1[r["doc"],r["sentence"],start][0] for start in r["locations"]]
        text=r["src"]
        for loc in (b,a):
            edits=verify_patch(r["src"],rows[loc]["alt"],rows[loc]["locations"])
            j,x,y=edits[0]
            text=text[:j]+y+text[j+len(x):]
        if text!=r["alt"]:
            raise ValueError("Double substitution construction mismatch")
        out.append((passing[a] and passing[b], passing[i]))
    return dict(n=len(out), both_single=sum(x for x,_ in out), combined=sum(y for _,y in out),
                both_and_combined=sum(x and y for x,y in out))


def analyze(rows,docs,passing):
    by=positions(rows)
    out={}
    for arm in ARMS:
        rank=leaders(rows,by,passing,arm)
        stats={doc["doc"]:capacity({k:v for k,v in rank.items() if k[0]==doc["doc"]}) for doc in docs}
        out[arm]=dict(docs=stats,median_bits=median(t["bits_any"] for t in stats.values()),
                      total_sites=sum(x["sites"] for x in stats.values()))
        if arm.endswith("N"):
            out[arm]["double"] = pair_count(rows,by,passing,arm)
    return out


def sample(rows, docs, passing):
    by=positions(rows)
    modes={arm:leaders(rows,by,passing,arm) for arm in ARMS}
    rng=Random(78001)
    picked=[]
    for doc in sorted(d["doc"] for d in docs):
        locs=sorted(k for k in by if k[0]==doc)
        rng.shuffle(locs)
        for k in locs[:4]:
            picked.append(dict(doc=doc, pair_ids={
                arm:v[k][0] if v[k] else None for arm,v in modes.items()}))
    return picked


def packets(rows,picked):
    ids=sorted({i for r in picked for i in r["pair_ids"].values() if i is not None})
    Random(78002).shuffle(ids)
    return {person:{i:dict(id=j,src=rows[i]["src"],alt=rows[i]["alt"])
            for j,i in enumerate(ids[n::len(PEOPLE)],1)}
            for n,person in enumerate(PEOPLE)}


def prepare(base, packs):
    for person,pack in packs.items():
        folder = base / "blind" / person
        folder.mkdir(parents=True,exist_ok=False)
        (folder/"RUBRIC.md").write_text(RUBRIC)
        save(folder/"items.json",list(pack.values()))
        print(person,len(pack))


def reviews(base,packs):
    result={}
    for person,pack in packs.items():
        folder=base/"blind"/person
        if ((folder/"RUBRIC.md").read_text()!=RUBRIC or
                read(folder/"items.json")!=list(pack.values())):
            raise ValueError("Blind packet changed")
        notes=read(folder/"grades.json")
        for (pair,t),g in zip(pack.items(),notes,strict=True):
            if (t["id"]!=g["id"] or not re.fullmatch("[01]{3}",g["grade"]) or
                    (g["grade"]!="111" and not g["note"].strip())):
                raise ValueError((person,t["id"],"invalid rating"))
            result[pair] = dict(judge=person, grade=g["grade"])
    return result


def summarize(picked,observed):
    out={}
    for arm in ARMS:
        judgments=[x["pair_ids"][arm] for x in picked]
        grades=[observed[i]["grade"] for i in judgments if i is not None]
        out[arm]=dict(sample=len(picked),admitted=len(grades),good=grades.count("111"),
            criteria=[sum(z[j]=="1" for z in grades) for j in range(3)])
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("mode",choices=("count","blind","finish"))
    args=parser.parse_args()
    base=args.folder
    if base.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Keep texts local outside the repository")
    docs=read(base/"docs.json")
    rows=read(base/"pairs.json")
    costs=read(base/"cost.json")
    if checksum(base/"pairs.json")!=costs["nli_sha"]:
        raise ValueError("Input pairs shifted")
    verify_rows(rows,docs)
    if args.mode=="count":
        print(analyze(rows,docs,[True]*len(rows))["P"])
        return
    valid=check_nli(rows,read(base/"base.json"))
    picked=sample(rows,docs,valid)
    pack=packets(rows,picked)
    if args.mode=="blind":
        prepare(base,pack)
        return
    tiny=check_nli(rows,read(base/"mini.json"))
    quality=reviews(base,pack)
    totals=summarize(picked,quality)
    lrt=analyze(rows, docs, valid)
    gn=totals["GN"]
    out=dict(docs=[public_info(d) for d in docs], costs=costs,
          base=lrt,mini=analyze(rows,docs,tiny), disagreements=sum(a!=b for a,b in zip(valid,tiny,strict=True)),
          selected=picked,ratings=quality,quality=totals,
          gate=gn["admitted"]>0 and gn["good"]>=0.8*gn["admitted"] and lrt["GN"]["median_bits"]>=16.05)
    save(base/"summary.json",out)
    print("Quality",totals,"Decision",out["gate"])


if __name__=="__main__":
    main()
