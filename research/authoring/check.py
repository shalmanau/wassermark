"""Second independent S25 assessors get the prescribed purchases, but no model labels."""
from pathlib import Path
import json
import sys
import numpy as np
from wassermark.entities import terms
from research.paired_entities.graded import audit
from .blind import load,ratings
from .workload import parameters


def prepare(root,models,grades,out):
    labels=ratings(grades)
    rows,run=load(root,models)
    records=[]
    review=[[] for _ in range(4)]
    for (i,m,a),r in sorted(rows.items()):
        rid=f"{i+1:02}/{m}/{a}"
        _,_,events,plain=parameters(i)
        target=plain if a=="plain" else events
        auto=audit(r["text"],target)
        if not auto:
            review[i//4].append((rid,terms(target),r["text"]))
        records.append(dict(r,grade=labels[i,m,a],id=rid,auto=auto))
    out.mkdir(exist_ok=True,parents=True)
    (out/"answers.json").write_text(json.dumps(dict(records=records,run=run),ensure_ascii=False,indent=2)+"\n")
    order={}
    for i,group in enumerate(review):
        np.random.default_rng([632937,i]).shuffle(group)
        order[i+1]=[v[0] for v in group]
        lines=["Сверь только исходные заказы с текстом. Оба человека, города и товара должны "
               "быть корректно связаны. Пример ошибочной доставки при правильном описании "
               "исходных заказов допустим. Пропущенная деталь, другой получатель, противоречие "
               "о заказе или подмена покупателя продавцом — ноль. Окончание, стиль и достоверность "
               "других утверждений не оценивай. Однозначный синоним допустим. Запиши по строке "
               "на вариант в порядке файла в fN.txt. В каждой строке 1 или 0, пробел и краткая причина."]
        for j,(_,t,text) in enumerate(group,1):
            lines.append(str(j)+" | "+" / ".join(" ".join(row) for row in t)+" | "+" ".join(text.split()))
        (out/f"{i+1}.txt").write_text("\n".join(lines)+"\n")
    (out/"order.json").write_text(json.dumps(order,indent=2)+"\n")
    print(len(labels),"ratings",[len(g) for g in review],"manual")


def finish(out):
    order=json.loads((out/"order.json").read_bytes())
    manual={}
    for i,ids in order.items():
        lines=(out/f"f{i}.txt").read_text().strip().splitlines()
        for rid,row in zip(ids,lines,strict=True):
            result,note=row.strip().split(maxsplit=1)
            assert result in ("0","1") and note.strip()
            manual[rid]=(result=="1",note)
    print(len(manual),"inspections")
    (out/"manual.json").write_text(json.dumps(manual,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    (finish if len(sys.argv)==2 else prepare)(*map(Path,sys.argv[1:]))
