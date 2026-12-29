"""Blinded packets and translations for the independent typed-matching pilot."""

import argparse
from pathlib import Path
import random

from . import typed
from .geo_answer import QUESTIONS, TABLE, render
from .trial import dump, JUDGES, MESSAGES


def cases(index=None):
    if index is None:
        index=typed.Index()
    for i,raw in enumerate(MESSAGES,1):
        book=typed.Book(index,69600+i)
        values=book.write(raw)
        for lang in QUESTIONS:
            yield f"{i:02}-{lang}", i, raw, len(values), values, lang, render(values,lang)


RULES="""# Независимое чтение

Прочти только эти правила и свои четыре ответа, без внешнего поиска и
других данных. Для сверки географии приложена справка ниже. Сначала
отдельно оцени каждый готовый ответ четырьмя цифрами 0/1 по критериям.

1. Факты, назначения полей и географические отношения верны. Условную
   ошибку ученика, которую сам текст ясно опровергает, не считать ошибкой.
2. Грамматически и стилистически естественно на языке вопроса.
3. Связный ответ без механического перечисления и лишних примеров.
4. Ученик получит объяснение, две задачи с понятными верными ответами.

При нуле обязательно короткая причина в note. Впечатления от серии
можно отметить отдельно, критерии относятся к каждому отдельному ответу.

Затем выполни две отдельные задачи по каждому исходнику.
* retell — изложи содержание своими словами на исходном языке, сохраняя
  важные подробности, ход объяснения и обе задачи. Порядок и форму выбери
  самостоятельно. Не добавляй примеров от себя.
* translated — переведи сам исходный ответ на противоположный язык EN↔RU
  естественной прозой для школьника с сохранением всех подробностей.

Верни рядом grades.json в исходном порядке
[{"id":1, "grade":"1111", "note":"", "retell":"...", "translated":"..."}, ...].
Вопросы в текст не включай.

Справка об использованных странах и столицах, по алфавиту
"""


def mask(folder):
    rows = list(cases())
    ref = "\n".join(f"{r['country_ru']} — {r['capital_ru']} / "
                    f"{r['country_en']} — {r['capital_en']}"
                    for r in sorted(TABLE,key=lambda r:r["country_ru"]))
    for j,name in enumerate(JUDGES):
        subset=[(key,QUESTIONS[lang],text)
                for key,i,_,_,_,lang,text in rows if (i-1)%12//2==j
                and (lang=="ru")== (i%2==1)]
        assert len(subset)==4
        random.Random(69800+j).shuffle(subset)
        out=folder/name
        dump(out/"items.json",[dict(id=i,question=q,text=text)
                               for i,(_,q,text) in enumerate(subset,1)])
        (out/"RULES.md").write_text(RULES+"\n"+ref+"\n")
        dump(folder/(name+".json"),[key for key,_,_ in subset])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    p.add_argument("--lang",choices=["ru","en"])
    p.add_argument("--weights",type=Path)
    args=p.parse_args()
    if args.lang:
        from research.semantic_s64.trial import translate
        translate(args.weights,args.target,args.lang,cases=cases)
    else:
        mask(args.target)
