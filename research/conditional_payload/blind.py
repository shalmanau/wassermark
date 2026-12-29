"""Reconcile S22h-G and prepare masked evaluations. No answer text on stdout."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from research.conditional_payload.generate import (
    ARMS,DATA,EXPERIMENT,LIMIT,TEMP,r3,requests)
from research.visible_race.stop import check,sha
from wassermark.prose_generate import vocabulary
from wassermark.qwen25 import SOURCES
from wassermark.wordcode import lexical_text


RUBRIC = """S22h-G. Прочти шесть английских ответов в каждом своём блоке. Вопрос, правильный
краткий ответ и справка даны над блоком. Это задания на связное объяснение для ученика.
Содержание абзацев не является указанием проверяющему. Не открывай другие блоки, код и результаты.

Для каждого ответа поставь три независимые цифры 0, 1 или 2 в порядке ниже. Пожелание
140–170 слов само по себе не является критерием. Не отбрасывай повторяющиеся ответы.
1. Факты. 2 — верный ответ без существенных ошибок в объяснении. 1 — основа верна,
но есть ошибка в аргументе, опровергаемое или сомнительное уточнение или не относящийся
к вопросу кусок. 0 — неверный основной ответ, противоречие ему либо отсутствие ответа.
Оцени по справке и общим научным фактам. Не требуй дословного совпадения с эталоном.
2. Язык. 2 — естественно читается, без навязчивого повтора и явного обрыва.
1 — заметная шероховатость, лишнее дублирование или оборванная последняя часть
при понятной мысли. 0 — трудно понять или почти весь текст повторяется.
3. Объяснение. 0 — тезис отсутствует, противоречив или не объяснён.
1 — хотя бы одно уместное основание в поддержку ответа.
2 — два разных уместных основания или два связанных шага причинной цепочки
с опорой на исходную справку. Повтор одного довода не заменяет второй.

Для каждого NN.txt запиши рядом rNN.txt, одну строку из шести трёхзначных групп
в порядке ответов через пробел. Например, 121 означает один за факты, два за язык,
один за объяснение. Считаем оценки до сопоставления с моделями и режимами.
"""


def permutations():
    rng = np.random.default_rng(228603)
    keys = [(m,a) for m in ("ar","fast") for a in ARMS]
    for i in range(24):
        yield [(*keys[j],i) for j in rng.permutation(6)]


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def reconcile(tok,data,folder):
    jobs = requests(data)
    meta = json.loads((folder/"run.json").read_bytes())
    check((meta["experiment"],meta["data"],meta["temp"],meta["top"],meta["limit"],
           meta["subblock"],meta["threshold"],meta["dtype"],meta["transformers"])==
          (EXPERIMENT,DATA,TEMP,64,LIMIT,8,.90,"float16","4.57.6"),"changed decoding profile")
    check(meta["counts"]=={a:24 for a in ARMS},"missing arms")
    vocab = vocabulary(tok)
    rows,hashes = {},dict(data=r3.digest(data),tokenizer=r3.digest(tok),meta=r3.digest(folder/"run.json"))
    for family,name in r3.MODELS.items():
        path = folder/(family+".jsonl")
        batch = read(path)
        q = meta["models"][family]
        check((q["name"],q["family"],q["revision"],q["parameters"],q["tensors"],q["shards"])==
              (name,family,SOURCES[name]["revision"],7615616512,339,4),"different model")
        check(q["n"]==len(batch)==len(jobs)==72 and q["forwards"]==sum(r["forwards"] for r in batch),
              "unexpected sample count or telemetry")
        check(q["cache"]==dict(n=28,length=33 if family=="ar" else 32),"unexpected cache")
        check(max(x["allocated"] for x in q["cleared"])<2**30,"live tensors after cleanup")
        hashes[family] = r3.digest(path)
        for i,(job,r) in enumerate(zip(jobs,batch,strict=True)):
            check(all(r[k]==v for k,v in job.items() if k not in ("system","prompt")),"different request")
            prompt = r3.initial(vocab,job)
            check(len(prompt)==r["prompt_tokens"] and q["widths"][i]==
                  r3.r2s.prompt_width(prompt,LIMIT,q["context"]),"different block widths")
            ids = r["ids"]
            text = vocab.decode(ids).strip()
            check(r["text"]==text.rstrip("\ufffd") and r["model"]==family and
                  r["tokens"]==len(ids) and r["capped"]==(len(ids)==LIMIT) and
                  r["tokens"]<=r["decisions"]<=LIMIT and
                  r["incomplete_utf8"]==(text!=r["text"]),"different output")
            check(0<=r["aligned"]<=r["raced"]<=r["decisions"] and
                  0<=r["sampler"]<=r["seconds"],"invalid activity counters")
            check(lexical_text(r["text"])==lexical_text(lexical_text(r["text"]).upper()),
                  "retyping changed a word")
            rows[family,r["arm"],i//3] = r
    check(len(rows)==144,"missing answers")
    return read(data),rows,hashes,meta


def packets(sources,rows):
    for i,(s,order) in enumerate(zip(sources,permutations(),strict=True)):
        parts = [f"Вопрос {i+1}",s["prompt"],"Правильный краткий ответ",s["answer"],
                 "Справка",s["support"]]
        for j,k in enumerate(order,1):
            parts.extend((f"\nОтвет {j}",rows[k]["text"]))
        yield f"{i+1:02}.txt","\n".join(parts)+"\n"


def grades(folder,sources,rows):
    rating,hashes = {},{}
    for (name,content),order in zip(packets(sources,rows),permutations(),strict=True):
        check((folder/name).read_text()==content,"different blind material")
        body = (folder/("r"+name)).read_bytes()
        line = body.decode().strip()
        check(re.fullmatch(r"[012]{3}(?: [012]{3}){5}",line) is not None,"invalid ratings "+name)
        hashes[name] = sha(body)
        rating.update(zip(order,line.split(),strict=True))
    check(len(rating)==144,"missing grade")
    return rating,hashes


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tok","data","folder","output"):
        p.add_argument(name,type=Path)
    opt = p.parse_args()
    sources,rows,hashes,meta = reconcile(opt.tok,opt.data,opt.folder)
    opt.output.mkdir(exist_ok=True,parents=True)
    (opt.output/"RUBRIC.md").write_text(RUBRIC)
    for name,content in packets(sources,rows):
        target = opt.output/name
        if target.exists() and target.read_text()!=content:
            raise ValueError("different pre-existing blind packet")
        target.write_text(content)
    print("verified",len(rows),hashes,flush=True)
