"""Create editor-only inputs without labels or information about the reader."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wassermark.relation_payload import RelationGame, WIDTH, edges, extract, solution

HERE = Path(__file__).parent
KEYS = (619211,619217,619223)
PROMPTS = {
    "rewrite": ("Rewrite this reading puzzle in natural English for another class, using different "
                "phrasing and sentence structures. Preserve the details and the question. "
                "Return only the new puzzle, without solving it.",768),
    "ru": ("Translate this reading puzzle into natural Russian for schoolchildren. "
           "Keep the details and the question. Return only the translation, without solving it.",1024),
    "de": ("Translate this reading puzzle into natural German for schoolchildren. "
           "Keep the details and the question. Return only the translation, without solving it.",1024),
}


def cases():
    rows = []
    for seed in KEYS:
        game = RelationGame(seed)
        for n in (8,10):
            plain = ("Quiz" if n==8 else "парк").encode("utf-8")
            number = np.random.default_rng([619229,seed,n]).bytes(WIDTH[n])
            for data in (plain,number):
                text = game.encode(data,animals=n)
                assignment = game.assignment(data,animals=n)
                assert extract(text)==(n,edges(assignment))
                hit = game.decode(text)
                assert hit.detected and hit.data==data
                rows.append(dict(id=len(rows),seed=seed,animals=n,text=text,
                                 solution=solution(assignment),data=data,graph=edges(assignment)))
    return rows


def rows():
    return [dict(id=i*len(PROMPTS)+j,input=case["text"],instruction=p,limit=limit)
            for i,case in enumerate(cases()) for j,(p,limit) in enumerate(PROMPTS.values())]


def blind(path):
    selected = (0,5,6,11)
    rng = np.random.default_rng(619239)
    puzzles = cases()
    data = [dict(id=i,text=puzzles[idx]["text"])
            for i,idx in enumerate(rng.permutation(selected))]
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    from research.rewriter4.tasks import pack
    tasks = rows()
    print(len(tasks),pack(tasks,folder=HERE,filename="gpu",out="s19-edits"))
