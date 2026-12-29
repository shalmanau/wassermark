"""Produce tables without source texts or keyed token scores."""
from pathlib import Path
import json
from .analyze import ALPHAS, RULES, display

HERE=Path(__file__).parent
NAMES={"H":"H","mask":"Маска","radial":"По группам"}
PARTS={"cnn":"CNN/DailyMail","gazeta":"Gazeta","sberquad":"SberQuAD","squad":"SQuAD"}


def pct(x):
    return f"{100*x:.3f}".replace(".",",")


def read(path):
    return json.loads((HERE/path).read_bytes())


def rows(sources):
    yield "| Выборка | Порог | Метод | q90 | q95 | Макс. | Выше 2α | q90 с поправкой | q95 | Макс. | Выше 2α |"
    yield "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name,p in sources.items():
        for a in map(str,ALPHAS):
            label="1%" if a=="0.01" else "0,1%"
            for rule in RULES:
                cols=[PARTS[name],label,NAMES[rule]]
                for mode in ("raw","adjusted"):
                    h=p['summary'][a][mode][rule]
                    cols.extend(pct(h[k]) for k in ("q90","q95","maximum"))
                    cols.append(str(h["over_double"]))
                yield "| "+" | ".join(cols)+" |"


def answers(name):
    yield "| Модель и условие | n | Метод | Порог | Без поправки | С поправкой | Качество |"
    yield "|---|---:|---|---:|---|---|---:|"
    for source,r in read(name+".json")["summary"].items():
        for rule in RULES:
            for a in map(str,ALPHAS):
                label="1%" if a=="0.01" else "0,1%"
                table=r[rule][a]
                cols=[source,str(r["n"]),NAMES[rule],label]
                for mode in ("raw","adjusted"):
                    t=table[mode]
                    cols.append(" / ".join(str(t[k]) for k in ("clean","worst","replace","delete","insert")))
                cols.append(" / ".join(str(t[k]) for k in ("clean_quality","worst_quality")))
                yield "| "+" | ".join(cols)+" |"


def render():
    sources=read("summary.json")["sources"]
    result=['# S66 · Таблицы проверки переноса',
            'Все частоты в процентах. После ± стоит стандартное отклонение (SD) по 128 ключам. Приведены парные 95%-е интервалы для относительного снижения SD. Выше 2α — число ключей из 128 с превышением удвоенного порога.',
            '## Исходный порог',display(sources,"raw"),'## Порог с поправкой',display(sources,"adjusted"),
            '## Высокие значения доли ложных тревог','\n'.join(rows(sources)),
            '## Проверка на ответах',
            'Числа по порядку — обнаружение в оригинале, гарантия для одной правки, оригинал вместе с заменой, удалением или вставкой. Последний столбец показывает одновременное выполнение всех требований качества для обнаружения и гарантии с поправкой. Общее число оригиналов в строке указано отдельно. Перенабор дал те же оценки, что и оригинал. Каждый текст обработан тремя детекторами.']
    for name in ("s55","s60"):
        if (HERE/(name+".json")).exists():
            result.extend(["### "+name.upper(),'\n'.join(answers(name))])
    return "\n\n".join(result)+"\n"


if __name__=="__main__":
    (HERE/"TABLES.md").write_text(render(),encoding="utf-8")
