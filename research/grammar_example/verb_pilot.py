"""Preregistered S30b corpus, concealed review and fixed Marian translations."""
from __future__ import annotations

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from wassermark import grammar_verb as gv
from .pilot import fixed_file,HERE,LANG,GROUPS

N=48
ARMS=("variable","found")


def writer(i):
    return gv.Exercise(gv.Key.demo(907001+i),mode="transfer")


def data(i):
    return np.random.default_rng([907007,i]).bytes(i%3) if i%3 else None


def package():
    if sha256(Path(gv.ge.__file__).with_suffix(".json").read_bytes()).hexdigest()!=(
        "516e36e8c5a351286956e5e4601d041fdea207f558620724ffead1d4124349c3"):
        raise ValueError("Frozen vocabulary changed")
    gv._lookup()
    rows=[]
    for i in range(N):
        sender=writer(i)
        proposals=sender.proposals(data(i),rng=np.random.default_rng([907019,i]))
        assert all(len(set(col))==3 for col in zip(*proposals,strict=True))
        selected=gv.best(proposals)
        row=dict(id=i,payload=data(i).hex() if i%3 else None,
                 candidates=proposals,issued=selected is not None)
        if selected is not None:
            row.update(choice=proposals.index(selected),
                       variable={s:gv.render(selected,s) for s in LANG},
                       found={s:gv.ge.render(selected[:-1],s) for s in LANG})
        rows.append(row)
    return rows


def packets(rows):
    order=np.random.default_rng(907043).permutation(N).tolist()
    files,refs={},{}
    for k,name in enumerate(GROUPS):
        assigned=order[k*16:k*16+16]
        texts=[(i,lang) for i in assigned if rows[i]["issued"] for lang in LANG]
        seq=np.random.default_rng([907049,k]).permutation(len(texts))
        refs[name]=[texts[j] for j in seq]
        files[name]=[dict(id=j,text=rows[i]["variable"][lang])
                     for j,(i,lang) in enumerate(refs[name])]
    return files,refs


def blind(rows,folder):
    packets_by_group,_=packets(rows)
    rubric=(HERE/"BLIND.md").read_text().replace("неожиданная находка","неожиданная ситуация")
    for name,file in packets_by_group.items():
        p=folder/name
        p.mkdir(parents=True,exist_ok=True)
        fixed_file(p/"items.json",file)
        (p/"RUBRIC.md").write_text(rubric)
        print(name,len(file),sha256((p/"items.json").read_bytes()).hexdigest())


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
    fixed_file(HERE/"verb_ratings.json",ratings)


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
    fixed_file(HERE/"verb_translations.json",outputs)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make",type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--models",type=Path)
    args=p.parse_args()
    task=package()
    fixed_file(HERE/"verb_examples.json",task)
    if args.make:
        blind(task,args.make)
    if args.freeze:
        freeze(task,args.freeze)
    if args.models:
        translate(task,args.models)
