"""Frozen cases, blinded packets, local machine translation."""

import argparse
import json
from pathlib import Path
import random

from . import code
from .answer import QUESTIONS, render


MESSAGES = (b"hu",)*12 + tuple(map(bytes.fromhex,
    "0000 0001 00ff 0100 0101 1234 4142 8000 d18f ff00 fffe ffff".split()))
JUDGES = ("root", "semantic", "diffusion")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def cases(index=None):
    if index is None:
        index = code.Index()
    for i, raw in enumerate(MESSAGES,1):
        book = code.Book(index, 69000+i)
        values = book.write(raw)
        for lang in QUESTIONS:
            yield f"{i:02}-{lang}", i, raw, len(values), values, lang, render(values,lang)


RULES = """# Независимое чтение

Оцени каждый ответ на указанный школьный вопрос. Для проверки собственных
знаний можно использовать прилагаемую выписку из периодической таблицы.
Соседние пакеты, другие файлы или внешние услуги не используй.
Сначала поставь четыре независимых балла 0/1 по самому ответу, без правок.

1. Факты и арифметика верны. Заряд иона задан как условие задачи,
   устойчивость частицы в природе доказывать не нужно.
2. Язык грамматически корректен, слог естественен для школьного объяснения.
3. Это связный ответ, все примеры имеют объяснительную функцию, нет
   механической череды названий или фактов ради объёма.
4. Изложение учит способу решения, обе задачи и ответы на месте.

При нуле обязательно укажи короткую причину в note. Однообразие между
ответами и общие впечатления можешь отметить отдельно, второй и третий
баллы относятся к каждому ответу в отдельности.

Затем выполни два отдельных задания по каждому исходному ответу.

* retell — самостоятельно изложи тот же ответ на его языке. Можно менять
  порядок и строить фразы по-своему. Сохрани важные детали, рассуждение
  и обе задачи с ответами. Не добавляй собственных примеров.
* translated — переведи исходный ответ на противоположный язык (EN↔RU)
  естественной прозой для школьника с сохранением всех подробностей.

Верни рядом grades.json в исходном порядке:
[{"id": 1, "grade":"1111", "note":"", "retell":"...", "translated":"..."}, ...].
Обрабатывай только ответы, сами вопросы в текст не включай.
"""


def mask(folder):
    from .answer import TABLE
    rows = list(cases())
    ref = "\n".join(f"{z} {row['ru']} {row['en']}" for z,row in TABLE.items())
    # No indication of ranks, original selection or detection in the packet.
    for j, name in enumerate(JUDGES):
        subset = [(key,QUESTIONS[lang],text)
                  for key,i,_,_,_,lang,text in rows if (i-1)%12//2 == j
                  and (lang=="ru") == (i%2 == 1)]
        assert len(subset) == 4
        random.Random(69700+j).shuffle(subset)
        out = folder/name
        dump(out/"items.json", [dict(id=i,question=q,text=text)
                                for i,(_,q,text) in enumerate(subset,1)])
        (out/"RULES.md").write_text(RULES + "\nВыписка из таблицы\n\n"+ref+"\n")
        dump(folder/(name+".json"), [key for key,_,_ in subset])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("--lang", choices=["ru","en"])
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    if args.lang:
        from research.semantic_s64.trial import translate
        translate(args.weights, args.target, args.lang, cases=cases)
    else:
        mask(args.target)
