"""Reproduce the original and the translated S31-F2 decision, without a model."""
from __future__ import annotations

import argparse
from pathlib import Path

from wassermark import cities as c
from wassermark.geo_fuzzy import FuzzyReader

from .blind import load
from .tasks import HERE,cases,rows


def verdict(hit,r):
    if not hit.detected:
        return "отказ" if r["marked"] else "чистый"
    if not r["marked"]:
        return "ложная выдача"
    return "верно" if (hit.bits,hit.value)==(r["bits"],r["num"]) else "ошибка"


def read(base,r,text):
    name_score=len(c.extract(text)&set(r["ids"]))
    print(f"Точно опознано мест {name_score}/4")
    for mode,title in (("base","S29"),("weighted","S31-F")):
        reader=FuzzyReader(base,variant=mode)
        for a in (.001,.01):
            h=reader.detect(text,alpha=a)
            result=verdict(h,r)
            suffix=f", {h.bits} бит, значение {h.value}, p ≤ {h.p:.7g}" if h.detected else ""
            if h.detected and not h.bits:
                suffix=f", только признак, p ≤ {h.p:.7g}"
            print(f"  {title} при α={a:g} — {result}{suffix}")


def run(row,file,show):
    _,translations=load(HERE)
    original=rows()[row]["input"]
    target=translations[row]["text"] if file is None else file.read_text(encoding="utf-8")
    r=cases()[row//2]
    base=c.CityReader(c.CityKey.demo(r["key"]))
    assert c.extract(original)==frozenset(r["ids"])
    print("Учебный пример, открытый воспроизводимый ключ, строка",row)
    print("Ожидается",f"{r['bits']} бит, значение {r['num']}" if r["marked"] and r["bits"]
          else "только признак" if r["marked"] else "отсутствие сообщения")
    print("Исходный текст")
    if show:
        print(original)
    read(base,r,original)
    print("Перевод HY-MT" if file is None else "Проверяемая версия")
    if show:
        print(target)
    read(base,r,target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--row",type=int,default=65,metavar="0..95")
    p.add_argument("--file",type=Path,help="read your retyped or edited version for the selected row")
    p.add_argument("--show",action="store_true",help="also print the two example texts")
    opts=p.parse_args()
    if not 0<=opts.row<96:
        p.error("expected a row from 0 to 95")
    run(**vars(opts))
