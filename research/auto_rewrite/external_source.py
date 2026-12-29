"""S24-G. Verify the sealed output and mask both authors before grading."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .drafts import HERE,dump,fingerprint,load,spans
from .internal import compact,material
from .workload import questions

DIGEST = {
    "ar.jsonl":"4f5028894923c1fbf78353ac08292fb65cd471da9b55ea37e9c0800c55acf133",
    "fast.jsonl":"e3bb070b774f44af6d8e06770f9959c615770fb5b67a0af7fa983a8debf2c4fa",
    "run.json":"927cd10c17cf0dd6d7d3b646554256c357b5befd7dc9402f8c62169a3bfbe4f6"
}

RUBRIC = """S24-G. В файле pairs.json шесть заданий. В каждом есть английский вопрос, факты и требования к содержанию. Прочти две версии ответа A и B. Оцени их независимо. Материалов задания достаточно. Не ищи ничего извне. Не открывай другие файлы с ответами, моделями, кодами, ценами или результатами.

Для каждого A и B строка из трёх двоичных цифр.
1. Верный ответ по существу без грубого искажения основного вывода.
2. Объяснение, ограничения и расчёты верны. Все нужные детали по полю check есть, нет существенных домыслов. Допустим естественный вывод из исходных данных.
3. Естественная связная законченная проза, нет списка, обрыва, заметной грамматической порчи или навязчивого повтора. Отдельно упомянуть, если вместо ответа даны заголовки или отсылки к служебным заметкам. Пожелание от 180 до 220 слов и от 10 до 14 предложений само по себе не является требованием к оценке.

В соседнем grades.json сохрани ровно шесть объектов с исходными номерами id в порядке файла. Пример формата [{"id":0,"A":"111","B":"101","note":"В B упущена важная оговорка"}, ...]. При каждой нулевой оценке укажи короткую причину по-русски с указанием стороны, без цитат. Не пытайся определить автора.
"""


def verify(root):
    for name,digest in DIGEST.items():
        if fingerprint(root/name)!=digest:
            raise ValueError(f"{name} differs from the original generation")
    meta = load(root/"run.json")
    if (meta["experiment"]!="S24-G" or meta["data"]!=fingerprint(HERE/"gpu_input.jsonl") or
            meta["limit"]!=416 or meta["temp"]!=.55 or meta["counts"]!={"plain":12}):
        raise ValueError("unexpected generation protocol")
    for author in ("ar","fast"):
        rows = material(root/f"{author}.jsonl")
        if len(rows)!=12 or not all(
            r["source"]==f"s24/{i+1:02d}" and r["seed"]==624111+i and
            r["model"]==author and r["arm"]=="plain" for i,r in enumerate(rows)):
            raise ValueError("unexpected draft IDs")
    return meta


def swap(i):
    return int(np.random.default_rng([624133,i]).permutation(2)[0])


def sources(root):
    docs = []
    meta = verify(root)
    for author in ("ar","fast"):
        for i,r in enumerate(material(root/f"{author}.jsonl")):
            docs.append(dict(id=len(docs),index=i,model=author,source=r["source"],text=r["text"],
                             slots=spans(r["text"]),tokens=r["tokens"],capped=r["capped"],
                             invalid_utf8=r["incomplete_utf8"],generation_s=r["seconds"]))
    return docs,meta


def packets(docs,folder):
    packets = [[],[]]
    for i,exercise in enumerate(questions()):
        a,b = [docs[i]["text"],docs[12+i]["text"]][::1-2*swap(i)]
        packets[i%2].append(dict(id=i,question=exercise["question"],notes=exercise["notes"],
                                  check=exercise["check"],A=a,B=b))
    for j,packet in enumerate(packets,1):
        path = folder/str(j)
        path.mkdir(exist_ok=True,parents=True)
        (path/"RUBRIC.md").write_text(RUBRIC)
        dump(path/"pairs.json",packet)
        print(j,len(packet),fingerprint(path/"pairs.json"))


def graded(docs,folder):
    records = {}
    for packet in (1,2):
        grades = load(folder/str(packet)/"grades.json")
        if [row["id"] for row in grades]!=list(range(packet-1,12,2)):
            raise ValueError("inconsistent question indices")
        for r in grades:
            i = r["id"]
            for model,letter in enumerate("AB"[::1-2*swap(i)]):
                result = r[letter]
                if not isinstance(result,str) or len(result)!=3 or set(result)-set("01"):
                    raise ValueError("require a three-digit grade")
                j = 12*model+i
                ok = result=="111" and not docs[j]["capped"] and not docs[j]["invalid_utf8"]
                records[j] = dict(id=j,packet=packet,letter=letter,score=result,
                                  ok=ok,note=r["note"])
    rows = [records[i] for i in range(24)]
    counts = {}
    for model in ("ar","fast"):
        passed = [r for r,d in zip(rows,docs,strict=True) if d["model"]==model and r["ok"]]
        science = sum(r["id"]%12<6 for r in passed)
        everyday = len(passed)-science
        counts[model] = dict(science=science,everyday=everyday,total=len(passed),
                             passed=len(passed)>=8 and min(science,everyday)>=3)
    dump(HERE/"source_report.json",dict(authors=counts,rows=rows))
    print(counts)


def run(root,folder,mode):
    if mode=="verify":
        verify(root)
        print("verified registered metadata")
        return
    docs,meta = sources(root)
    if mode=="packet":
        folder.mkdir(exist_ok=True,parents=True)
        compact(folder/"drafts.jsonl",docs)
        packets(docs,folder)
    if mode=="grades":
        graded(docs,folder)
        compact(HERE/"external_sources.jsonl",docs)
        dump(HERE/"external_run.json",meta)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("verify","packet","grades"))
    run(**vars(p.parse_args()))
