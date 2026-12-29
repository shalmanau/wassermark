"""One editor and one fresh judge per question. Neither saw the corresponding S36 answers."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from research.word_boundary.workload import QUESTIONS,ARMS
from research.word_boundary.blind import REVIEWERS, safe_write

HERE=Path(__file__).parent
ORIGINAL=HERE.parent/"word_boundary"
NAMES=REVIEWERS[:3]
EDITING="""Тебе дают по четыре ответа без идентификаторов метода и статуса метки. Цель — выпустить самый близкий к исходнику вариант, который можно показать школьнику. Исправь существенные ошибки в объяснении и русском языке, удали повторы и лишние вставки, если они мешают, и заверши оборванное предложение. Сохраняй верные фрагменты, стиль и порядок. Не переписывай весь ответ заново ради красивой формы. Если фраза ясная и верная, оставь её как есть. Не используй внешнюю модель, детектор, лог от генератора или информацию о том, какой режим мог породить текст. Не пытайся сохранять, ломать или угадывать метку.

В файле items.json список из 16 входов, в каждом id от 1 до 16, вопрос и ответ. Для каждого id запиши в edits.json объект формата {"1": [["исходный отрывок", "исправленный отрывок"]], "2": [], ...}. Нужны ровно все 16 строковых ключей. Пары применяются по очереди, каждое искомое вхождение должно встретиться ровно один раз. Пустая замена удаляет фрагмент, пустой массив [] сохраняет ответ полностью. Можно вместо массива написать полную корректированную строку, если это проще для очень плохого исходника. В результат не добавляй комментарии. Не меняй сам вопрос. Используй свой файл. Проверь синтаксис и уникальность замен командой из задания, затем сообщи о готовности.
"""


def roles(i):
    past=REVIEWERS[i//3]
    ed=NAMES[(i//3+1)%3] if i<9 else NAMES[i-9]
    reviewer=NAMES[(NAMES.index(ed)+1)%3]
    assert len({ed,reviewer,past})==3
    return past,ed,reviewer


def sequence(person,which):
    col=1 if which=="edit" else 2
    subset=[i for i in range(len(QUESTIONS)) if roles(i)[col]==person]
    assert len(subset)==4
    rng=np.random.default_rng([635661,col,NAMES.index(person)])
    return [(i,a) for i in rng.permutation(subset).tolist() for a in rng.permutation(ARMS).tolist()]


def originals():
    rows=json.loads((ORIGINAL/"answers.json").read_bytes())
    t={(r["source"],r["arm"]):r["text"] for r in rows}
    assert len(t)==48
    return t


def pack(root,which,source):
    known=set()
    snaps={}
    for person in NAMES:
        base=root/which/person
        base.mkdir(parents=True,exist_ok=True)
        items=[]
        for j,k in enumerate(sequence(person,which),1):
            assert k not in known
            known.add(k)
            items.append(dict(id=j,question=QUESTIONS[k[0]],answer=source[k]))
        safe_write(base/"items.json",json.dumps(items,ensure_ascii=False,indent=2)+"\n")
        instructions=EDITING if which=="edit" else (HERE/"REVIEW.md").read_text()
        safe_write(base/"RUBRIC.md",instructions)
        snaps[person]=sha256((base/"items.json").read_bytes()).hexdigest()
    assert len(known)==48
    print(which,snaps)


def transform(t,actions):
    if isinstance(actions,str):
        result=actions
    else:
        if not isinstance(actions,list):
            raise ValueError("Expected ordered patch list or corrected text")
        result=t
        for a,b in actions:
            if not isinstance(a,str) or not isinstance(b,str) or not a or result.count(a)!=1:
                raise ValueError("Each source span must occur exactly once: "+repr(a))
            result=result.replace(a,b,1)
    if not result.strip():
        raise ValueError("Do not remove the whole answer")
    return result


def unique(pairs):
    if len(pairs)!=len(dict(pairs)):
        raise ValueError("Repeated key")
    return dict(pairs)


def check_edits(path):
    pack=json.loads((path/"items.json").read_bytes())
    changes=json.loads((path/"edits.json").read_bytes(),object_pairs_hook=unique)
    assert set(changes)=={str(i) for i in range(1,17)}
    texts=[]
    for item in pack:
        try:
            texts.append(transform(item["answer"],changes[str(item['id'])]))
        except ValueError as e:
            raise ValueError(f"Answer {item['id']}: {e}") from e
    print(path.name,len(texts),"answers checked")
    return texts


def merge(root):
    src=originals()
    rows=[]
    for person in NAMES:
        base=root/"edit"/person
        texts=check_edits(base)
        items=json.loads((base/"items.json").read_bytes())
        for j,((i,arm),t) in enumerate(zip(sequence(person,"edit"),texts,strict=True)):
            assert src[i,arm]==items[j]["answer"] and items[j]["id"]==j+1
            prev,editor,judge=roles(i)
            rows.append(dict(source=i,arm=arm,editor=editor,original_reviewer=prev,
                             reviewer=judge,text=t))
    assert len(rows)==len({(r["source"],r["arm"]) for r in rows})==48
    safe_write(HERE/"edited.json",json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    return {(r["source"],r["arm"]):r["text"] for r in rows}


def freeze(root):
    marks=[]
    edited={(r["source"],r["arm"]):r["text"] for r in json.loads((HERE/"edited.json").read_bytes())}
    for person in NAMES:
        path=root/"review"/person
        items=json.loads((path/"items.json").read_bytes())
        grades=(path/"grades.txt").read_text().split()
        assert len(grades)==16 and all(re.fullmatch(r"[01]{2}",v) for v in grades)
        for j,((i,a),grade) in enumerate(zip(sequence(person,"review"),grades,strict=True)):
            assert edited[i,a]==items[j]["answer"] and items[j]["id"]==j+1
            marks.append(dict(source=i,arm=a,reviewer=person,grade=grade))
    safe_write(HERE/"ratings.json",json.dumps(marks,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["edit","check","review","freeze"])
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    if a.task=="check":
        check_edits(a.folder)
    elif a.task=="edit":
        pack(a.folder,"edit",originals())
    elif a.task=="review":
        pack(a.folder,"review",merge(a.folder))
    elif a.task=="freeze":
        freeze(a.folder)
