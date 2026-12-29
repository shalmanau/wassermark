"""Generate once, freeze public materials and create concealed review packets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from wassermark import grammar_example as ge

HERE = Path(__file__).parent
GROUPS = ("methods","diffusion","coord")
LANG = ("en","ru")
DIRECT = "first"
PICK = "best"


def writer(i):
    return ge.Exercise(ge.GrammarKey.demo(889001+i))


def specification(i):
    if i>=24 or not i%3:
        return None
    return np.random.default_rng([889007,i]).bytes(i%3)


def fixed_file(path, data):
    text = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if path.exists() and path.read_text()!=text:
        raise ValueError(f"{path} changed")
    path.write_text(text)


def package():
    if sha256(Path(ge.__file__).with_suffix(".json").read_bytes()).hexdigest()!=(
        "516e36e8c5a351286956e5e4601d041fdea207f558620724ffead1d4124349c3"):
        raise ValueError("Frozen vocabulary changed")
    rows = []
    for i in range(32):
        m = specification(i)
        if i<24:
            options = writer(i).proposals(m,rng=np.random.default_rng([889019,i]))
        else:
            options = ge.plain(np.random.default_rng([889031,i]))
        assert all(len(set(col))==3 for col in zip(*options,strict=True))
        selected = ge.best(options)
        variants = {}
        for label, choice in ((DIRECT,options[0]),(PICK,selected)):
            if label==DIRECT and i>=24:
                continue
            if choice is None:
                variants[label]=None
            else:
                variants[label]=dict(index=options.index(choice),
                                     en=ge.render(choice,"en"),ru=ge.render(choice,"ru"))
        rows.append(dict(id=i,marked=i<24,data=None if m is None else m.hex(),
                         candidates=options,merit=list(map(ge.merit,options)),examples=variants))
    return rows


def packets(rows):
    assert [r["id"] for r in rows]==list(range(32))
    order = np.random.default_rng(889043).permutation(24).tolist()
    files, refs = {}, {}
    for j,key in enumerate(GROUPS):
        assigned = order[8*j:8*j+8] + (list(range(24,32)) if key=="coord" else [])
        unique = {}
        for i in assigned:
            for label, ex in rows[i]["examples"].items():
                if ex is None:
                    continue
                for lang in LANG:
                    unique.setdefault(ex[lang], []).append((i,label,lang))
        texts = list(unique)
        ids = np.random.default_rng([889049,j]).permutation(len(texts))
        files[key]=[dict(id=k,text=texts[p]) for k,p in enumerate(ids)]
        refs[key]=[unique[texts[p]] for p in ids]
    return files,refs


def blind(rows,folder):
    packets_by_group,_=packets(rows)
    for name,file in packets_by_group.items():
        p=folder/name
        p.mkdir(parents=True,exist_ok=True)
        fixed_file(p/"items.json",file)
        (p/"RUBRIC.md").write_bytes((HERE/"BLIND.md").read_bytes())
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
    fixed_file(HERE/"ratings.json",ratings)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make",type=Path)
    p.add_argument("--freeze",type=Path)
    args=p.parse_args()
    task=package()
    fixed_file(HERE/"examples.json",task)
    if args.make:
        blind(task,args.make)
    if args.freeze:
        freeze(task,args.freeze)
