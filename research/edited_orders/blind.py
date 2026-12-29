"""One independent block per reviewer. Do not query the reader until the grades are saved."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from .tasks import HERE,jobs,ARMS

PANELS=("coord","diffusion","methods","semantic")


def raw(root):
    path=HERE/"gpu_input.jsonl"
    digest=sha256(path.read_bytes()).hexdigest()
    run=json.loads((root/"run.json").read_bytes())
    assert digest==run["data"] and run["n"]==450
    inputs=jobs()
    assert [json.loads(s) for s in path.read_bytes().splitlines()]==inputs
    out=list(map(json.loads,(root/"outputs.jsonl").read_bytes().splitlines()))
    assert sorted(r["id"] for r in out)==list(range(450))
    records={r['id']:r for r in out}
    for r in inputs:
        assert r['limit']==records[r['id']]['limit']
    return run,records,inputs


def ids(panel):
    j=PANELS.index(panel)
    pool=[5*(8*k+j)+a for k in (2,4,8) for a in range(len(ARMS))]
    return np.random.default_rng([635117,j]).permutation(pool).tolist()


def write(path,text):
    if path.exists() and path.read_text()!=text:
        raise ValueError(f"Different content at {path}")
    path.write_text(text)


def make(root,folder):
    _,records,inputs=raw(root)
    for name in PANELS:
        dest=folder/name
        dest.mkdir(exist_ok=True,parents=True)
        items=[dict(id=j+1,instruction=inputs[i]['instruction'],source=inputs[i]['input'],
                    answer=records[i]["text"]) for j,i in enumerate(ids(name))]
        write(dest/"RUBRIC.md",(HERE/"BLIND.md").read_text())
        write(dest/"items.json",json.dumps(items,ensure_ascii=False,indent=2)+"\n")
        print(name,len(items),sha256((dest/"items.json").read_bytes()).hexdigest())


def freeze(folder):
    ratings={}
    for name in PANELS:
        grades=(folder/name/"grades.txt").read_text().split()
        if len(grades)!=15 or not all(re.fullmatch(r'[01]{3}',g) for g in grades):
            raise ValueError("Check 15 ratings for "+name)
        ratings.update(dict(zip(ids(name),grades,strict=True)))
    assert len(ratings)==60
    write(HERE/"ratings.json",json.dumps(ratings,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--make",type=Path)
    ap.add_argument("--freeze",action="store_true")
    args=ap.parse_args()
    if args.make:
        make(args.make,args.folder)
    if args.freeze:
        freeze(args.folder)
