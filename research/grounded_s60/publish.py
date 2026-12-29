"""Compact S60 tables. Verify all downloadable evidence before publishing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from .audit import analyze
from .items import jobs, HERE

GROUP={"ar4-en":"Qwen3 4B EN","ar4-ru":"Qwen3 4B RU","ar-en":"Qwen2.5 7B EN","fast-en":"Fast-dLLM 7B EN"}


def read(path):
    return json.loads(path.read_bytes())


def gate(profile):
    key=f"{profile}_gate"
    folder=HERE/"evidence"/profile/"profile"
    hashes=read(HERE/f"audit_{key}.json")
    if set(hashes)!={p.name for p in folder.iterdir() if p.is_file()}:
        raise ValueError("unexpected evidence")
    for p,h in hashes.items():
        if hashlib.sha256((folder/p).read_bytes()).hexdigest()!=h:
            raise ValueError("run changed")
    scores=read(HERE/f"scores_{key}.json")
    grades=read(HERE/f"quality_{key}.json")
    current=read(HERE/f"report_{key}.json")
    batch=[]
    for family in (("ar4",) if profile=="ar4" else ("ar","fast")):
        tasks=[j for j in jobs("gate") if family=="ar4" or j["lang"]=="en"]
        rows=[json.loads(line) for line in (folder/(family+".jsonl")).read_bytes().splitlines()]
        for j,r in zip(tasks,rows,strict=True):
            tag=family+"-"+j["source"]+"-"+j["arm"]
            assert r["tokens"]==len(r["ids"]) and r["model"]==family
            assert all(r[k]==v for k,v in j.items() if k not in ("channel","prompt","system"))
            batch.append((tag,j,r))
    if len(batch)!=32 or current!=analyze(batch,scores,grades):
        raise ValueError("summary differs")
    return current["groups"]


def dec(x,n=1):
    return f"{x:.{n}f}".replace(".",",")


def cells(items):
    return " | ".join(map(str,items))


def render():
    data={**gate("ar4"),**gate("paired")}
    lines=["# S60 · Сравнение по назначениям", "",
           "В каждой строке четыре ответа на одни и те же четыре вопроса. Вариант «со справкой» имеет ту же системную инструкцию. Приведено число совместных одобрений двух проверяющих. C обозначает основной ответ, F — отсутствие иных фактических ошибок, L — язык и форму, E — завершённость, R — отсутствие повторов, CF и CFLER — одновременное выполнение.",
           "", "## Качество, длина и доля совпадений со справкой","",
           "| Модель | Информация | Запись | C | F | L | E | R | CF | CFLER | Слова, медиана | Общие четвёрки, % |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    det=["", "## Метка H в исходном тексте и после правок","",
         "В каждом столбце дано число из четырёх. Сырая доля и гарантия до поправки указаны первыми. Другие значения получены после поправки по ключу. Столбцы с правками требуют пройти проверку также на оригинале. CF и CFLER рассматриваются одновременно с гарантией. Строки без метки служат проверкой обработки и слишком малы для измерения уровня ложных срабатываний.",
         "", "| Модель | Информация | Запись | Цель | Сразу | Гарантия | С поправкой | Замена | Удаление | Вставка | Гарантия с поправкой | +CF | +CFLER |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    run=["","## Подсчёт времени","",
         "Время чтения и гарантии — медианы по четырём на CPU, в мс. Прямые проходы отражают все решения, включая проверки блоков. Скорость по выходным токенам получается делением их общего числа на суммарное время генерации. Для батчей 4B время раздельных условий не идентифицируется. Маска означает нераскрытый фрагмент слева от позиции.",
         "", "| Модель | Информация | Запись | Токены | Решения | С маской | Проходы | По лимиту | Токенов/с | Чтение | Гарантия |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group,label in GROUP.items():
        cohort=data[group]
        for mode,source in (("question","Вопрос"),("notes","Со справкой")):
            for arm,mark in (("plain","Нет"),("pivot","H")):
                c=cohort[mode]["arms"][arm]
                assert c["n"]==4 and c["copy_n"]==4
                prefix=[label,source,mark]
                q=c["quality"]["both"]
                tick=c["runtime"]
                lines.append("| "+cells(prefix+[q[k] for k in ("C","F","L","E","R","CF","CFLER")]+[
                    dec(tick["words"]["median"]),dec(100*c['mean_copy_fraction'])])+" |")
                s=c["measures"]["pivot"]
                for alpha,name in (("0.01","1%"),("0.001","0,1%")):
                    raw=s["values"][alpha]
                    cal=s["calibrated"][alpha]
                    vals=prefix+[name,raw["clean"]["pass"],raw["worst"]["pass"]]
                    vals+=[cal[k]["original_and_edit"] for k in ("clean","replace","delete","insert","worst")]
                    vals+=[cal["worst"][k] for k in ("CF","CFLER")]
                    det.append("| "+cells(vals)+" |")
                speed=dec(tick["tokens_per_second"],2) if "tokens_per_second" in tick else "—"
                run.append("| "+cells(prefix+[tick[k] for k in ("tokens","decisions","masked","forwards","capped")]+
                                         [speed,dec(s["read_ms"],2),dec(s["check_ms"],2)])+" |")
    return "\n".join(lines+det+run)+"\n"


if __name__=="__main__":
    (HERE/"TABLES.md").write_text(render(),encoding="utf-8")
