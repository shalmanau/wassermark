"""Preserve an anonymized reading order with no hidden score information."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from wassermark.wordcode import words
from .run import MODES, options, questions

ORDER = [(m,c) for m in ("ar4","fast") for c in MODES]


def shuffled(i):
    return [ORDER[j] for j in np.random.default_rng(364275+i).permutation(8)]


def responses(root,i):
    data = {}
    for model,arm in ORDER:
        row = json.loads((root/f"{model}-{i}-{arm}.json").read_bytes())
        key,opt = options(i,arm)
        assert (row["arm"],row["model"],row["question"],row["seed"]) == (arm,model,i,364272+i)
        assert row["bits"]==opt["bits"] and row["value"]==opt["value"]
        assert row["sha256"] == hashlib.sha256(row["text"].encode()).hexdigest()
        data[model,arm] = row
    return data


def prepare(root,out,ids):
    out.mkdir(exist_ok=True,parents=True)
    for i in ids:
        rows = responses(root,i)
        q,c = questions("ar4")[i]
        material = [q,c,questions("fast")[i][0]]
        for j,k in enumerate(shuffled(i),1):
            material.append(str(j)+" "+" ".join(rows[k]["text"].split()))
        result = "\n".join(material)+"\n"
        (out/f"{i+1:02}.txt").write_text(result)
        print(i+1,len(rows),len(result))


def decode(root,ratings,i):
    rows = responses(root,i)
    path = ratings/f"r{i+1:02}.txt"
    lines = [v for v in path.read_text().splitlines() if v.strip()]
    for k,line in zip(shuffled(i),lines,strict=True):
        score,*edit = line.split()
        if len(score)!=4 or set(score)-set("01"):
            raise ValueError(f"{path} {line}")
        data = rows[k]
        data["grade"] = score
        data["edit"] = edit
        data["natural"] = None
        if edit != ["-"]:
            was,new = edit[:2]
            count = int(edit[2]) if len(edit)==3 else 1
            prev,nxt = words(was),words(new)
            if (len(prev)!=1 or len(nxt)!=1 or nxt==prev or count < 1 or len(edit)>3):
                raise ValueError(f"{path} {line}")
            tokens = words(data["text"])
            hits = [j for j,t in enumerate(tokens) if t==prev[0]]
            if len(hits)<count:
                raise ValueError(f"{path} {line}")
            tokens[hits[count-1]] = nxt[0]
            data["natural"] = " ".join(tokens)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("ids",nargs="*",type=int)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    ids = [i-1 for i in a.ids] if a.ids else list(range(6))
    if a.check:
        for i in ids:
            print(i+1,len(decode(a.root,a.out,i)))
    else:
        prepare(a.root,a.out,ids)
