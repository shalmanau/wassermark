"""S19b. Never put truth labels or keys into inputs for the rewriting model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.relation_payload.tasks import PROMPTS
from wassermark.relation_payload import WIDTH, edges, extract, extract_graph, solution
from wassermark.relation_picnic import JointGame, choose, recode
from research.relation_payload.word_check import canonical_overview

HERE = Path(__file__).parent
PILOT = (619351,619357)
TEST = (619401,619409,619427)
THEMES = ("concert","picnic")


def cases(pilot):
    rows = []
    for seed in PILOT if pilot else TEST:
        reader = JointGame(seed)
        for n in (8,10):
            if pilot:
                messages = [("STAR" if n==8 else "роза").encode("utf-8")]
            else:
                fixed = ("PLAY" if n==8 else "игра").encode("utf-8")
                messages = [fixed,np.random.default_rng([619431,seed,n]).bytes(WIDTH[n])]
            for data in messages:
                a = reader.assignment(data,animals=n)
                for theme in THEMES:
                    text = reader.encode(data,animals=n,theme=theme)
                    label,canonical = choose(text)
                    assert label==theme and extract(canonical)==(n,edges(a))
                    other = text if theme=="picnic" else recode(text)
                    assert canonical_overview(canonical) and canonical_overview(other)
                    assert not extract_graph(other)[2]
                    hit = reader.decode(text)
                    assert hit.detected and hit.data==data
                    rows.append(dict(id=len(rows),seed=seed,theme=theme,animals=n,text=text,
                                     solution=solution(a),data=data,graph=edges(a)))
    return rows


def rows():
    return [dict(id=i*len(PROMPTS)+j,input=case["text"],instruction=p,limit=limit)
            for i,case in enumerate(cases(False)) for j,(p,limit) in enumerate(PROMPTS.values())]


def blind(path):
    examples = cases(True)
    order = np.random.default_rng(619433).permutation([1,3,5,7])
    items = [dict(id=i,text=examples[j]["text"]) for i,j in enumerate(order)]
    Path(path).write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    from research.rewriter4.tasks import pack
    tasks = rows()
    print(len(tasks),pack(tasks,folder=HERE,filename="gpu",out="s19b-edits"))
