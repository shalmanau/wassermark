"""Generate the prespecified numerical tables for S38-G without accessing the text."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from research.payload_boundary.reader import MODES, ALPHAS
from research.payload_boundary.negative import HERE


def table(head,rows):
    return ["| "+" | ".join(head)+" |","|"+"---|"*len(head),
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def pair(data, name):
    return " / ".join(str(data.get(view,{}).get(name,0)) for view in ("clean","natural"))


def outcomes(z):
    rows = []
    for alpha in ALPHAS:
        for method in MODES:
            d = z["marked"][str(alpha)][method]
            t = z["joint"][str(alpha)][method]
            rows.append([f"{100*alpha:g}%",method,
                         *[pair(d,k) for k in ("raw_right","known_right","right",
                                               "wrong_number","wrong_width","abstain")],
                         t["both"],t["strict_both"]])
    return table(["Уровень","Вариант","Лидер","Известен размер","Верно","Чужой номер",
                  "Чужой размер","Отказ","Оба","Оба и качество"],rows)


def breakdown(z):
    result = []
    for alpha in ALPHAS:
        rows = []
        for width in ("8","16"):
            arm = z["arms"][width]
            for method in MODES:
                d = arm["outcomes"][str(alpha)][method]
                t = arm["joint"][str(alpha)][method]
                f = d["forced"]
                rows.append([width,method,*[pair(d,k) for k in ("raw_right","known_right","right")],
                             t["both"],t["strict_both"],t["any_wrong"],
                             f.get("right",0),f["every_and_original"]])
        result.extend([f"### При уровне {100*alpha:g}%",""])
        result.extend(table(["Биты","Вариант","Лидер","Известен размер","Верно","Оба",
                             "Оба и качество","С ошибкой","Механические / 60","Все пять и исходник / 12"],rows))
    return result


def quality(z):
    rows = []
    for arm,title in (("plain","Без метки"),("presence","Метка"),("8","8 бит"),("16","16 бит")):
        t = z["arms"][arm]["telemetry"]
        rows.append([title,*t["quality"],t["strict"],t["missing"],t["capped"],
                     t["median_words"],round(t["median_seconds"],2),round(t["ms_per_id"],2),
                     round(t["entropy"],3),f'{t["aligned"]}/{t["raced"]}'])
    return table(["Запись","Язык","Факты","Конец","Проза","Все","Без правки","Лимит",
                  "Слов","Секунд","мс/BPE","H, нат","Совпало / гонок"],rows)


def controls(z):
    rows = []
    for alpha in ALPHAS:
        for mode in MODES:
            p = z["arms"]["plain"]["outcomes"][str(alpha)][mode]
            local = z["arms"]["presence"]["outcomes"][str(alpha)][mode]
            rows.append([f"{100*alpha:g}%",mode,pair(p,"false"),pair(local,"right"),
                         pair(local,"wrong_width")])
    return table(["Уровень","Вариант","Ложное принятие / 12","Присутствие / 12",
                  "Указан чужой размер / 12"],rows)


def known8(z, neg):
    rows = []
    for alpha in ALPHAS:
        for m in MODES:
            q = z["known8"][str(alpha)][m]
            def fmt(rule):
                a = [r for r in neg["observations"] if r["rule"]==rule and r["method"]==m
                     and r["alpha"]==alpha]
                assert len(a)==36 and all(r["n"]==5956 for r in a)
                return sum(r["count"] for r in a)
            rows.append([f"{100*alpha:g}%",m,pair(q,"raw_right"),pair(q,"raw_wrong"),
                         pair(q,"guard_right"),pair(q,"guard_wrong"),fmt("raw"),fmt("guard")])
    return table(["Уровень","Вариант","Верно","Чужой номер","Верно с рангом",
                  "Ошибка с рангом","Ложные","С рангом"],rows)


def render(z, meta, neg):
    # Keep post-run interpretation exclusive to the exact, verified run.
    # Synthetic fixtures and future replications should only render their own tables.
    digest = hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()
    def observed(*paragraphs):
        return paragraphs if digest=="3ea474294a2fd4e24ffe3ea6483e95dda637e943c15b8b0f876f55c69839092e" else ()
    p,crit = z["primary"], z["criteria"]
    e = meta["meta"]
    word = "выполнен" if crit["confirm"] else "не выполнен"
    quality_flags = ", ".join(f"{n} бит — "+("да" if crit["quality_"+n] else "нет")
                              for n in ("8","16"))
    raw = z["joint"]["0.01"]
    signal = z["signal"]
    lines = ["# S38-G. Проверка на двенадцати новых русских вопросах","",
        "[Заранее заданные условия](GPU_PLAN.md) · [входные задания](workload.py) · "
        "[ответы и слепые оценки](gpu_answers.json) · [каждое решение](gpu_decisions.json.gz) · "
        "[итоги](gpu_results.json) · [контроль S38-GN](gpu_negative.json) · "
        "[отпечатки исходников](gpu_manifest.json)","",
        "Каждый вопрос предъявляли одной и той же модели в четырёх режимах. Сравнение A, H и D "
        "меняет только способ чтения записанного ответа. Для 8 и 16 бит A использует все BPE, "
        "H — первые BPE слов после пробела, D удваивает вклад таких BPE. Счётчики адресов "
        "сохраняют полную историю. Во всех трёх схемах признак без номера учитывает все BPE. "
        "Уровни указаны для случайного ключа. Обоснование и ограничения даны в [S38](README.md).","",
        f"**Первичный критерий {word}.** На одних и тех же 24 ответах с числом при 1% "
        f"весь номер и размер до и после одной редакторской замены одновременно верны у "
        f"{raw['A']['both']}/24 обычным способом A и {raw['H']['both']}/24 по границам H. "
        f"Добавилось {p['gains']}, потеряно {p['losses']}. Новых ошибочных выдач H на этих "
        f"двух видах текста — {p['new_wrong']}.","",
        f"Парные разности по вопросам {p['blocks']}. Односторонняя проверка по всем "
        f"знакам блоков даёт {p['more_extreme_or_equal']}/4096, p={p['p']:.6g}. "
        "Симметрия разностей под нулём и независимость вопросов требуются для статистической "
        "интерпретации. Это открытые задания, отобранные авторами. Другие сравнения описательны.","",
        f"Выполнены ли условия по качеству и чтению H при 1%? {quality_flags}. "
        f"Дополнительный контроль калиброванного профиля известной длины 8 бит "
        f"{'пройден' if crit['guarded_known8'] else 'не пройден'}. Для прикладного вывода требуются "
        "все относящиеся к режиму критерии. Эти данные относятся к авторегрессионной модели.","",
        *observed(
            "## Что показал этот опыт","",
            "У H после замены остались 7 из 8 ранее прочитанных сообщений. Для пользователя, "
            "который ещё не проверял ответ, успех на обеих версиях составляет 7 из 24. "
            "По двум ширинам вместе преимущество появилось лишь в двух блоках из двенадцати. "
            "У остальных разность нулевая. Из четырёх равновероятных комбинаций знаков ненулевых "
            "разностей при принятой нулевой модели одна даёт наблюдаемую сумму. Эти данные "
            "не подтверждают преимущество H над A.","",
            "Ни один из 24 ответов с числом не совместил полное качество с чтением до и после "
            "замены. На исходниках без маркировки также ни одного полностью принятого ответа. "
            "Приписать именно метке низкое качество по этому опыту нельзя. Передача "
            "одного или двух байтов в обычном русском ответе остаётся ненадёжной.","",
        ),
        "## Полное чтение из 24 сообщений","",
        "Черта разделяет исходный ответ и правку. Лидер означает уникальное совпадение без "
        "порога при известной ширине. Затем проверка с порогом при той же информации. Остальные "
        "столбцы используют автоматический выбор 0/8/16. «Оба» требует двух правильных "
        "решений на одной реплике. Пропущенная замена означает неуспех устойчивости.","",
        *outcomes(z),"## Две ширины по отдельности","",
        "По 12 ответов в каждой ячейке. Ошибка — хотя бы одна неверная выдача на исходнике "
        "или после содержательной замены. Механические замены с изменённой длиной BPE не "
        "обязаны сохранять смысл. Для каждой позиции меняли только одно слово.","",
        *breakdown(z),"## Исходные ответы","",
        "По 12 на режим. Проверяли исследователи-ассистенты вслепую, один на ответ. "
        "Язык, факты, завершённость и связную прозу проверяли раздельно. Семантика — вопросы "
        "1–4, методы — 5–8, координатор — 9–12. Число слов и время указаны по медиане, "
        "стоимость токена — по сумме времени. Энтропия измерена после top-64 и температуры. "
        "Лимит означает достижение 482 токенов, не обязательно обрыв. Последний столбец "
        "показывает совпавшие видимые адреса из числа использованных соревнований.","",
        *quality(z),
        f"Qwen3-4B-Instruct-2507, {e['device']}. Запись {e['run']:.1f} с, "
        f"подготовка {e['fetch']+e['load']+e['warm']:.1f} с. Пиковая память тензоров "
        f"{e['peak']/2**30:.2f} ГиБ. Среди {signal['total']} адресов в ответах с числом "
        f"{signal['heads']} границ. Средний избыток над ожидаемым баллом по верному "
        f"номеру на границах {signal['head_excess']:+.2f}, в прочих местах "
        f"{signal['inner_excess']:+.2f}. Это не прямое измерение информативности окончания.","",
        *observed(
            "У 8 и 16 бит время на BPE выше исходного примерно на 2,9% и 3,0% соответственно. "
            "Сравниваем отношение суммарного времени к суммарному числу токенов. Траектории "
            "разные, доверительного интервала для замедления нет.","",
        ),
        "## По 12 ответов без метки и только с признаком","",
        *observed(
            "Читатель H сохранил признак на обеих версиях 9/12 при 1% и 7/12 при 0,1%. "
            "Вместе с качеством это 1 и 0 ответов соответственно. Один из 12 ответов без "
            "метки после замены привёл к ложной тревоге при 1%. Такая малая группа "
            "не измеряет частоту редкой ошибки с нужной точностью.","",
        ),
        *controls(z),
        "## Защитный порог при заранее известных 8 битах","",
        "Усечение до 160 слов одинаковое на отмеченных ответах и контролях. "
        "Правильность и ошибки чтения — из 12 сообщений. Ложное чтение — из 214 416 попыток, "
        "17 868 текстов по 12 карт. Объём независимых данных не умножается. Повторно использованы "
        "контроли S34, отдельная первая половина задаёт максимальную защитную ранговую поправку. "
        "Этот тест не определяет FPR автоматического режима 0/8/16.","",
        *known8(z,neg),
        "## Сверка","",
        "Файл ответов содержит все сгенерированные ID, тексты, четыре оценки и нормализованный "
        "результат правки. Программа verify_pilot сверяет итог с двумя отдельными читателями, "
        "а распределение первичной парной разности пересчитывает через целые коэффициенты "
        "вместо прямого перебора знаков. В манифесте questions.jsonl соответствует "
        "[gpu_input.jsonl](gpu_input.jsonl). Версия загрузчика и список файлов закреплены "
        "в [gpu.json](gpu.json).","",
        *observed(
            "Повторное чтение 48 исходников и 48 правок каждым из двух самостоятельных "
            "читателей A и H подтвердило все 192 набора оценок. Независимое вычисление "
            "парного p дало 0,25. При втором запуске файлы решений и итогов побайтно совпали.","",
        ),
        "Таблицы можно получить из опубликованных ответов без модели и без доступа к Kaggle. "
        "Запускать из корня проекта с PYTHONPATH=src и закреплённым tokenizer.json Qwen3-0.6B.","",
        "```bash",
        "d=research/payload_boundary",
        "python -m research.payload_boundary.pilot ../scratch/qwen/Qwen3-0.6B/tokenizer.json /tmp/s38g",
        "cmp /tmp/s38g/gpu_results.json \"$d/gpu_results.json\"",
        "python -m research.payload_boundary.verify_pilot ../scratch/qwen/Qwen3-0.6B/tokenizer.json \"$d\"",
        "python -m research.payload_boundary.pilot_report \"$d\" /tmp/S38-G.md",
        "```",""]
    return "\n".join(lines)


if __name__=="__main__":
    root, dest = map(Path,sys.argv[1:3])
    dest.write_text(render(json.loads((root/"gpu_results.json").read_bytes()),
                           json.loads((root/"gpu_answers.json").read_bytes())["provenance"],
                           json.loads((HERE/"gpu_negative.json").read_bytes())))
