"""Frozen structure and context rules for S30d. See STRUCTURE_PLAN.md."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re

import numpy as np

from wassermark import grammar_verb as gv
from . import structure
from .pilot import fixed_file,HERE,LANG,GROUPS

N=48
ARMS=("base","syntax","full")
ASSESSED=("base","full")


def writer(i):
    return gv.Exercise(gv.Key.demo(919001+i),mode="transfer")


def data(i):
    return np.random.default_rng([919007,i]).bytes(i%3) if i%3 else None


def package():
    if len(structure.DATIVE)!=67:
        raise ValueError("Bad place table")
    for idx,form in enumerate(structure.DATIVE):
        assert gv.extract(form)[5]==frozenset({idx})
    old=json.loads((HERE/"verb_examples.json").read_bytes())
    used={tuple(z) for r in old for z in r["candidates"]}
    rows=[]
    for i in range(N):
        sender=writer(i)
        proposals=sender.proposals(data(i),rng=np.random.default_rng([919019,i]))
        style=i//3%3
        assert all(len(set(col))==3 for col in zip(*proposals,strict=True))
        before=gv.best(proposals)
        after=structure.best(proposals)
        assert (after is None)==(before is None)
        row=dict(id=i,payload=data(i).hex() if i%3 else None,style=style,
                 candidates=proposals,issued=after is not None,
                 overlap=sum(q in used for q in proposals))
        if after is not None:
            row.update(choice=[proposals.index(q) for q in (before,after)],
                       surface=[structure.kind(q,style) for q in (before,after)],
                       base={s:gv.render(before,s) for s in LANG},
                       syntax={s:structure.render(before,s,style) for s in LANG},
                       full={s:structure.render(after,s,style) for s in LANG})
        rows.append(row)
    return rows


def packets(rows):
    order=np.random.default_rng(919043).permutation(N).tolist()
    files,refs={},{}
    for k,name in enumerate(GROUPS):
        assigned=order[k*16:k*16+16]
        unique={}
        for i in assigned:
            if rows[i]["issued"]:
                for arm in ASSESSED:
                    for lang in LANG:
                        unique.setdefault(rows[i][arm][lang],[]).append((i,arm,lang))
        texts=list(unique)
        seq=np.random.default_rng([919049,k]).permutation(len(texts))
        refs[name]=[unique[texts[j]] for j in seq]
        files[name]=[dict(id=j,text=texts[h]) for j,h in enumerate(seq)]
        assert len(files[name])<=64
    return files,refs


def blind(rows,folder):
    packets_by_group,_=packets(rows)
    rubric=(HERE/"BLIND.md").read_text().replace("неожиданная находка","неожиданная ситуация")
    for name,file in packets_by_group.items():
        p=folder/name
        p.mkdir(parents=True,exist_ok=True)
        fixed_file(p/"items.json",file)
        (p/"RUBRIC.md").write_text(rubric)
        print(name,len(file))


def freeze(rows,folder):
    by_group,_=packets(rows)
    ratings={}
    for name,expected in by_group.items():
        path=folder/name
        assert json.loads((path/"items.json").read_bytes())==expected
        grades=json.loads((path/"grades.json").read_bytes())
        for g,item in zip(grades,expected,strict=True):
            assert g["id"]==item["id"] and re.fullmatch(r"[01]{3}",g["grade"])
            assert set(g)=={"id","grade","note"}
            assert g["grade"]=="111" or g["note"].strip()
        ratings[name]=grades
    fixed_file(HERE/"structure_ratings.json",ratings)


def translate(rows,models):
    import torch
    from research.bilingual_prose.prepare import translated

    torch.set_num_threads(1)
    included=[r for r in rows if r["issued"]]
    report,outputs={},{}
    for direction in ("en-ru","ru-en"):
        inputs=[[r[a][direction[:2]] for r in included] for a in ARMS]
        results,info=translated(inputs,models/direction,direction)
        gc.collect()
        report[direction]=info
        outputs[direction]={a:{str(r["id"]):v for r,v in zip(included,values,strict=True)}
                            for a,values in zip(ARMS,results,strict=True)}
    fixed_file(HERE/"structure_translations.json",outputs)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make",type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--models",type=Path)
    args=p.parse_args()
    task=package()
    fixed_file(HERE/"structure_examples.json",task)
    print("S30b overlap",sum(r["overlap"] for r in task))
    if args.make:
        blind(task,args.make)
    if args.freeze:
        freeze(task,args.freeze)
    if args.models:
        translate(task,args.models)
