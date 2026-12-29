"""Issue a masked pair of paragraphs to each of three other sessions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.phrase_s65.patches import sentences
from research.prose_model.trees import ATOM
from .catalog import HERE, ORIGIN, load, save

GROUPS = {"coord":(4,5), "methods":(1,6), "diffusion":(2,3)}
RULES = """# S74. Независимая оценка отдельных правок

Прочитай только эту инструкцию и items.json. Исходники вымышленные. Для каждой
позиции в двух абзацах посмотри на предложение, где квадратными скобками
выделено одно слово. Мысленно замени только его по очереди каждым предложенным
вариантом. Остальные слова и предложения остаются как в исходном абзаце.
Не накапливай замены, не выбирай единственного победителя.

Поставь каждому варианту три оценки 0 или 1 в указанном порядке.

1. В этом абзаце сохраняются все факты, оценки, сила и охват утверждений,
   участники, время и отношения. Правдоподобный другой факт не засчитывается.
2. Сохраняются грамматика, согласование, управление и синтаксическая связь.
3. Оборот звучит естественно в регистре исходного абзаца. Учитывай
   сочетаемость и новый повтор. Оценивай именно качество языка, отдельно от
   истинности факта.

По каждому заданию сохрани в grades.json в исходном порядке один объект.
Поле scores — список троек в порядке options. В note кратко объясни отказы
с указанием слова, если их несколько. Пример структуры для двух вариантов

```json
[{"id":1,"scores":["111","011"],"note":"Изменён признак во втором варианте."}]
```

В общей сложности 14 заданий. Сообщи после сохранения. До этого не читай
кода, чужих пакетов или прошлых оценок.
"""


def packets(catalog):
    sources = {d["id"]:d["text"] for d in load("source.json",ORIGIN)}
    for judge, ids in GROUPS.items():
        rng = Random("review-s74-v1-"+judge)
        packets, links = [], []
        for doc in ids:
            lines = sentences(sources[doc])
            rows = [(i,r) for i,r in enumerate(catalog) if r["review"] and r["doc"]==doc]
            assert len(rows)==7
            rng.shuffle(rows)
            questions = []
            for i,r in rows:
                line = lines[r["sentence"]].strip()
                t = list(ATOM.finditer(line))[r["position"]]
                assert t.group() == r["original"]
                order = list(range(len(r["choices"])))
                rng.shuffle(order)
                shown = line[:t.start()]+"["+t.group()+"]"+line[t.end():]
                items = [r["choices"][k]["word"] for k in order]
                questions.append(dict(id=1+len(links),sentence=shown,options=items))
                links.append((i,order))
            packets.append(dict(source=sources[doc],questions=questions))
        yield judge,packets,links


def review(catalog, root, join=False):
    results = []
    for judge,packet,links in packets(catalog):
        folder = root/judge
        if not join:
            folder.mkdir(parents=True,exist_ok=False)
            (folder/"RULES.md").write_text(RULES)
            save(folder/"items.json",packet)
            print(judge, len(links),sum(len(order) for _,order in links))
            continue
        assert packet == load("items.json",folder) and RULES == (folder/"RULES.md").read_text()
        grades = load("grades.json",folder)
        print(judge,sha256((folder/"grades.json").read_bytes()).hexdigest())
        for j,((i,order),grade) in enumerate(zip(links,grades,strict=True),start=1):
            assert grade["id"] == j
            scores = [None]*len(order)
            for k,score in zip(order,grade["scores"],strict=True):
                assert isinstance(score,str) and len(score)==3 and set(score)<={"0","1"}
                scores[k] = score
            assert set(scores)=={"111"} or grade["note"].strip()
            results.append(dict(index=i,judge=judge,scores=scores,note=grade["note"]))
    if join:
        assert len(results)==42
        return sorted(results,key=lambda x:x["index"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    res = review(load("catalog.json"),a.root,a.out is not None)
    if a.out is not None:
        save(a.out,res)
