"""Evaluate the frozen S61 paraphrase candidates and collect independent grades."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from research.prose_model.priced import cardinality
from research.trace_s49.cpu import save
from wassermark.wordcode import words
from .pilot import ARMS,HERE,SOURCE,distance,rankings,sha,split


RUBRIC="""# S61 · Русские предложения

Сравните каждую исходную фразу с предложенной версией. Не открывайте другие данные,
программы и оценки до передачи разметки. Исходные фразы взяты из коротких биографий.
Каждую пару оцените самостоятельно по трём независимым критериям. При существенном
сомнении ставьте 0, успех обозначайте 1.

1. Сохранены все участники, факты, время, отрицания, причинные связи, уточнения и сила
утверждения. Нет добавленной неподтверждённой подробности. Изменение акцента само по
себе допустимо.
2. Нет новых ошибок грамматики, употребления, пунктуации, согласования или неясной ссылки.
3. Обычная естественная русская фраза без тяжёлой инверсии, канцелярита или лишних повторов.

Рядом запишите grades.txt по одной строке на ID. Формат «номер трицифры краткая причина».
Если все три равны 1, можно без причины. Сопоставьте каждый номер ровно один раз.
"""


def verify(path):
    s=json.loads(path.read_text())
    if s['metadata']['source']!=sha(HERE/'pilot.py') or s['metadata']['input']!=sha(SOURCE):
        raise ValueError("unverified proposal source")
    docs=json.loads(SOURCE.read_text())
    items=[(d['id'],i,t) for d in docs for i,t in enumerate(split(d['text']))]
    for (doc,slot,text),row in zip(items,s['records'],strict=True):
        if (row["doc"],row['slot'],row['source'])!=(doc,slot,text):
            raise ValueError('incompatible text')
        if len(row['proposals'])!=16 or [(p['width'],p['index']) for p in row['proposals']]!=[(w,i) for w in (0,6) for i in range(8)]:
            raise ValueError("incomplete search")
        choices=[v for v in row['proposals'] if 'reject' not in v]
        if rankings(choices)!=row['best']:
            raise ValueError('ranking changed')
        if not all(v["cost"]==distance(words(text),words(v["text"])) and
                   math.isclose(v['gain'],min(v['forward_gain'],v['reverse_gain'])/v['cost']) for v in choices):
            raise ValueError("implausible score")
    return s['records']


def capacity(rows):
    n=sum(len(words(item['source'])) for item in rows)
    b=n//4
    stats={}
    for rule in ("all","positive"):
        groups=[]
        for item in rows:
            pool=[dict(text=item["source"],cost=0)]
            pool.extend(v for v in item['proposals'] if "reject" not in v and (rule=="all" or v["gain"]>0))
            groups.append(pool)
        low=cardinality(groups,b)
        high=cardinality(groups,b,private=False)
        if not 1<=low<=high:
            raise ValueError('broken counting bound')
        stats[rule]=dict(sizes=list(map(len,groups)),private_lower=low,formal_upper=high,
                         log2_upper=math.log2(high),
                         union_bound={str(count):min(1.,high*count/2**27) for count in (1,8,65,1032)})
    return dict(words=n,budget=b,stats=stats)


def order(rows,reviewer):
    selected=[(i,j) for i,row in enumerate(rows) for j in sorted({k for k in row['best'].values() if k is not None})]
    random.Random("S61-19-"+str(reviewer)).shuffle(selected)
    return selected


def review(rows,folder,reviewer,join):
    base=folder/str(reviewer)
    items=order(rows,reviewer)
    if not join:
        base.mkdir(parents=True,exist_ok=False)
        (base/"RULES.md").write_text(RUBRIC)
        for k,(i,j) in enumerate(items):
            with (base/f"p{1+k//12:02d}.md").open("a") as f:
                f.write(f"### {k+1}\nИсходная фраза — {rows[i]['source']}\n\n"
                        f"Версия — {rows[i]['proposals'][j]['text']}\n\n")
        return len(items)
    path=base/'grades.txt'
    marks={}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        num,grade,*reason=line.split(maxsplit=2)
        if (not 1<=int(num)<=len(items) or len(grade)!=3 or set(grade)-set('01') or
                ('0' in grade and not reason)):
            raise ValueError("invalid review "+num)
        i,j=items[int(num)-1]
        tag=f"{i}-{j}"
        if tag in marks:
            raise ValueError("duplicate "+num)
        marks[tag]=dict(grade=grade,reason=reason[0] if reason else "")
    if len(marks)!=len(items):
        raise ValueError("incomplete review")
    return dict(digest=sha(path),marks=marks)


def summary(rows,reviews):
    groups={}
    for rule in ARMS:
        decisions=[]
        for i,row in enumerate(rows):
            j=row["best"][rule]
            if j is None:
                decisions.append(None)
                continue
            marks=[reviews[r]["marks"][f"{i}-{j}"]["grade"] for r in ("1","2")]
            strict="".join(a if a==b else '0' for a,b in zip(*marks,strict=True))
            decisions.append(dict(both=strict,grades=marks,position=i,cost=row["proposals"][j]['cost']))
        cases=[v for v in decisions if v is not None]
        groups[rule]=dict(total=len(decisions),coverage=len(cases),pass_both=sum(v['both']=="111" for v in cases),
                          per_criterion=[sum(v["both"][i]=='1' for v in cases) for i in range(3)],
                          per_reader=[sum(v["grades"][i]=="111" for v in cases) for i in (0,1)],
                          counts=dict(Counter(v['both'] for v in cases)),decisions=decisions)
    c=groups["positive"]
    best=max(groups[k]["pass_both"] for k in ("first","nearest","reverse"))
    passed=(3*c["coverage"]>=2*len(rows) and 5*c['pass_both']>=4*c['coverage'] and c['pass_both']>=best+2)
    return dict(quality_gate=passed,groups=groups)


def run(path,folder,join):
    rows=verify(path)
    details={str(k):capacity([r for r in rows if r["doc"]==k]) for k in sorted({r['doc'] for r in rows})}
    scale=sum(doc["stats"]["positive"]["union_bound"]["1032"]>=.5 for doc in details.values())>=2
    rejected=Counter(v.get("reject","admitted") for r in rows for v in r['proposals'])
    stats=dict(sha=sha(path),sentences=len(rows),seconds=sum(r["seconds"] for r in rows),counts=dict(rejected),
               capacity=details,capacity_gate=scale)
    save(HERE/"capacity.json",stats)
    print("capacity",scale,"sentences",len(rows),stats["counts"])
    for k,data in details.items():
        print(k,[(name,round(v["log2_upper"],2),round(v["union_bound"]["1032"],4)) for name,v in data["stats"].items()])
    reviewers={str(i):review(rows,folder,i,join) for i in (1,2)}
    if join:
        save(HERE/"reviews.json",reviewers)
        results=summary(rows,reviewers)
        save(HERE/"quality.json",results)
        for name,val in results["groups"].items():
            print(name,val["pass_both"],val["coverage"],val["per_criterion"])
        print("quality",results["quality_gate"])
    else:
        print("review sizes",reviewers)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--join",action="store_true")
    a=cli.parse_args()
    run(a.path,a.folder,a.join)
