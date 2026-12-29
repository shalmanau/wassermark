"""Reproduce the masked eight outputs from S56-M4 synthetic inputs only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .anchors import Reader,prepare,select
from .combine import DIGEST
from .trees import TreeEditor


HERE=Path(__file__).parent
GROUPS={"coordinator":2,"methods":3,"semantic":3}
GUIDE='''Сравните исходный вымышленный абзац source с версией candidate.
Дайте три независимые цифры в следующем порядке.
1. Сохранены все факты, участники, условия и связи. Смена грамматического фокуса сама по себе не ошибка.
2. Нет новых грамматических, лексических или пунктуационных ошибок и новых неоднозначных ссылок.
3. Обычная, естественная и связная русская проза без заметно неудобных инверсий, повторов имён и канцелярских оборотов. Учитывайте и исходную версию.
При существенном сомнении поставьте 0. Кратко локализуйте проблему в note без указания режима или предположений о способе записи.
Рядом сохраните grades.json как массив [{"id":1,"grade":"111","note":"..."}] по одному на каждый ID из input.json. Читайте только этот файл и input.json данной папки до сохранения grades.
'''


def pack(root,model):
    from research.prose_variants.syntax import Syntax
    syntax=Syntax(model)
    raw=(HERE.parent/"prose_variants"/"withheld.json").read_bytes()
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("fixed synthetic inputs required")
    measurements=json.loads((HERE/"m4.json").read_bytes())["results"]
    cases=[]
    for item in json.loads(raw):
        doc=item["id"]
        metrics=measurements[str(doc)]["profiles"]
        grids=TreeEditor(syntax).sets(item["text"])
        for method in ("N","W"):
            p=metrics[method]
            g=grids[method]
            if sum(max(v["weight"]-v["cost"] for v in group) for group in g)>=1024:
                raise ArithmeticError("penalty overflows")
            costs=[[dict(v,cost=1023*v["cost"]+v["weight"]) for v in group] for group in g]
            budget=1024*p["budget"]+1023
            for trial in p["trials"]:
                key=np.random.default_rng([56,trial["seed"]]).bytes(32)
                reader=Reader(key)
                search=prepare(costs,reader,budget)
                if search[-1]:
                    raise ArithmeticError("unexpected cap")
                output=select(reader,costs,search,budget,16,0x6875)
                if (output and output["cost"]//1024)!=trial["priority"]:
                    raise ArithmeticError("changed success or cost")
                if output:
                    cases.append(dict(method=method,document=doc,seed=trial["seed"],source=item["text"],
                                      candidate=output["text"],distance=output["cost"]//1024,
                                      penalty=output["cost"]%1024))
    rng=np.random.default_rng([56,4,2845])
    rng.shuffle(cases)
    if len(cases)!=sum(GROUPS.values()):
        raise ArithmeticError("wrong number")
    index=0
    for name,n in GROUPS.items():
        folder=root/name
        folder.mkdir(parents=True,exist_ok=True)
        packet=[]
        for _ in range(n):
            case=cases[index]
            index+=1
            case.update(id=index,group=name)
            packet.append({k:case[k] for k in ("id","source","candidate")})
        (folder/"RUBRIC.md").write_text(GUIDE)
        (folder/"input.json").write_text(json.dumps(packet,indent=2,ensure_ascii=False)+"\n")
    (root/"manifest.json").write_text(json.dumps(cases,indent=2,ensure_ascii=False)+"\n")


def score(root):
    cases=json.loads((root/"manifest.json").read_bytes())
    for name in GROUPS:
        packet=json.loads((root/name/"grades.json").read_bytes())
        part={v["id"]:v for v in cases if v["group"]==name}
        if sorted(p["id"] for p in packet)!=sorted(part):
            raise ValueError("grading IDs disagree")
        for entry in packet:
            if len(entry["grade"])!=3 or not set(entry["grade"])<={"0","1"}:
                raise ValueError("three binary decisions expected")
            part[entry["id"]].update(grade=entry["grade"],note=entry["note"])
    for k in ("N","W"):
        grades=[r["grade"] for r in cases if r["method"]==k]
        print(k,len(grades),[sum(g[i]=="1" for g in grades) for i in range(3)],grades.count("111"))
    (HERE/"m4_review.json").write_text(json.dumps(cases,ensure_ascii=False,indent=1)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--model",type=Path)
    args=p.parse_args()
    if args.model is not None:
        pack(args.directory,args.model)
    else:
        score(args.directory)
