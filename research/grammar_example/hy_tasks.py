"""Generate a fresh short-text holdout before HY-MT and matched Marian translation."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from wassermark import grammar_verb as gv
from . import structure,workload
from .pilot import fixed_file,HERE,LANG

N=48
INSTRUCTIONS={
    "en":"Translate the following sentence into Russian. Return only the translation.",
    "ru":"Переведи следующее предложение на английский язык. Верни только перевод.",
}


def data(i):
    return np.random.default_rng([944007,i]).bytes(i%3) if i%3 else None


def reader(i):
    return gv.Exercise(gv.Key.demo(944001+i),mode="transfer")


def exercises():
    used={tuple(z) for name in ("verb","structure")
          for r in json.loads((HERE/(name+"_examples.json")).read_bytes())
          for z in r["candidates"]}
    for i in range(len(workload.TASKS)):
        for arm in ("plain","example"):
            used.update(workload.candidates(i,arm))
    rows=[]
    for i in range(N):
        options=reader(i).proposals(data(i),rng=np.random.default_rng([944019,i]))
        winner=structure.best(options)
        rec=dict(id=i,payload=data(i).hex() if i%3 else None,
                 overlap=sum(q in used for q in options),
                 candidates=options,issued=winner is not None)
        if winner:
            rec.update(choice=options.index(winner))
            for lang in LANG:
                rec[lang]=structure.render(winner,lang,i//3%3)
                assert gv.extract(rec[lang])==tuple(frozenset({z}) for z in winner)
        rows.append(rec)
    return rows


def jobs(rows):
    results=[]
    for r in rows:
        if r["issued"]:
            for j,lang in enumerate(LANG):
                results.append(dict(id=2*r["id"]+j,input=r[lang],
                                    instruction=INSTRUCTIONS[lang],limit=96))
    return results


def pack():
    rows=exercises()
    fixed_file(HERE/"hy_examples.json",rows)
    jobs_list=jobs(rows)
    raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in jobs_list).encode()
    file=HERE/"hy_input.jsonl"
    if file.exists() and file.read_bytes()!=raw:
        raise ValueError("Input corpus changed")
    file.write_bytes(raw)
    print("S30b-d/G overlap",sum(r["overlap"] for r in rows))
    print("Frozen",len(jobs_list),sha256(raw).hexdigest())


if __name__=="__main__":
    pack()
