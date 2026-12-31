"""Rebuild the two clean S185 examples and check them with a standalone reader.

From the project root, after producing precision.jsonl and precisionFinal:

    python scripts/pack_native.py read.pyz
    PYTHONPATH=src:. python -m research.meaning_precision.demo \
        precision.jsonl precisionFinal read.pyz wassermark-4bytes.zip
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from research.meaning_native.challenge import one
from research.meaning_native.demo import independently_read, verify
from research.meaning_native.outcomes import reviewed
from research.meaning_native.panels import lines
from scripts import pack_native
from wassermark.meaning_text import words

from .confirmation import messages

RESULTS = Path(__file__).with_name("final")
COUNTS = {
    # before, after, ru, word, phrase
    "6340315": (1000, 1002, 999, 1002, 1001),
    "6210784": (1000, 1001, 1001, 1001, 998),
}
INTRO = """# Четыре байта в русском тексте · S185

Распакуйте архив и откройте папку с `read.pyz` в терминале.
Для чтения нужны Python 3.11 или новее, `read.pyz` и один файл с текстом.
Программа работает без сети, моделей и ключа. Сообщение доступно каждому.

~~~sh
python -I -S read.pyz 6340315/after.txt
python -I -S read.pyz 6340315/ru.txt
python -I -S read.pyz 6340315/word.txt
python -I -S read.pyz 6340315/phrase.txt
python -I -S read.pyz 6340315/before.txt
~~~

В Linux вместо `python` можно написать `python3`, в Windows — `py -3.12`.
Для второго примера замените номер папки на `6210784`. В нём обсуждается
уголовное дело о сексуальном насилии над несовершеннолетней.

## Что напечатает программа

В `before.txt` лежит исходный фрагмент. Из него независимо получили
`after.txt` с четырьмя случайными байтами и `ru.txt` с двумя русскими буквами.
Восемь шестнадцатеричных цифр передают 32 бита. Две буквы тоже занимают
четыре байта в UTF-8, но при выборе из 33 букв несут около 10,09 бита.

Другой ИИ-редактор изменил в `after.txt` одно слово (`word.txt`) или одну
фразу (`phrase.txt`). Каждую правку применили отдельно. Прочерк в таблице
означает ответ «Подтверждённое сообщение не найдено.» и код выхода 1.
В скобках указано число слов. Словом считается последовательность букв и цифр.

| Файл | 6340315 | 6210784 |
|---|---:|---:|"""
CREDITS = """## Как выбраны примеры

Для каждой из 40 статей делали одну попытку на сообщение. Только в двух
случаях программа точно прочитала произвольные 32 бита и при слепой вычитке
ИИ не нашёл даже мелких недостатков в правках. В архив вошли **оба** этих
примера. Версии тех же статей с двумя буквами тоже прошли без замечаний.

| Итог с учётом отказов редактора | 32 бита | Две буквы |
|---|---:|---:|
| Точное чтение | 27/40 | 37/40 |
| Точное чтение без серьёзных замечаний | 16/40 | 31/40 |
| Точное чтение без замечаний | 2/40 | 17/40 |

После замены слова программа извлекла 15 из 27 сообщений длиной 32 бита,
после замены фразы — 1 из 27. Человеческой вычитки и проверки фактов не было.
В исходном фрагменте о Ковале уже есть пропуски, например «В мае в Лондоне
проходила , где…». Тексты сохранены без дополнительных исправлений.

## Источники и лицензия

Авторы исходных статей — участники русской Википедии. Фрагменты и все
их изменённые версии распространяются по [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
[Снимок от 1 ноября 2023 года, часть 13](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru/train-00013-of-00021.parquet).
Редактор Wassermark версии `076a589`. Исходный код читалки находится
внутри `read.pyz` и в [репозитории](https://github.com/shalmanau/wassermark).
Контрольные суммы файлов приведены в `SHA256SUMS`.
"""


def checked_cases(rows, results):
    """Recompute the selection from every vote, including the shared cases."""
    report = json.loads((results / "report.json").read_bytes())
    pair = [{"id": r["id"], "clean": r["trials"]["ru"]["ok"]} for r in rows]
    rebuilt = {}
    reviewed(rows, pair, results / "ratings", rebuilt)
    assert rebuilt["review"] == report["review"]
    assert len(rows) == report["n"] == 40
    selected = {}
    for trial, arm, target in (
        ("raw0", "local", (27, 16, 2)),
        ("ru", "comparison", (37, 31, 17)),
    ):
        review = report["review"][arm]
        sent = report["local"][trial]["sent"]["k"]
        assert sent == len(review["decisions"])
        assert (sent, review["passed"]["k"], review["spotless"]["k"]) == target
        selected[trial] = {i for i, decision in review["decisions"].items() if decision["clean"]}
    assert selected["raw0"] == set(COUNTS)
    assert selected["raw0"] <= selected["ru"]


def check_pair(assignment, did, arm, original, marked):
    cases = [v for v in assignment["key"].values() if v["id"] == did and v["arm"] == arm]
    assert cases
    for case in cases:
        for side in ("A", "B"):
            data = marked if side == case["output"] else original
            assert sha256(data).hexdigest() == case["sha" + side]


def example(source, folder, reader, archive, results=RESULTS):
    if not __debug__:
        raise RuntimeError("Run without -O so that verification is enabled")
    if archive.suffix != ".zip" or archive.is_symlink():
        raise ValueError("Expected an ordinary .zip filename")
    originals = {r["id"]: r for r in lines(source)}
    rows = lines(results / "076a589" / "metrics.jsonl")
    checked_cases(rows, results)
    metrics = {row["id"]: row for row in rows}
    assert originals.keys() == metrics.keys() and len(metrics) == 40
    ratings = results / "ratings"
    assignment = json.loads((ratings / "assignment.json").read_bytes())
    notes = json.loads((ratings / "change" / "review.json").read_bytes())
    edits = {assignment["edits"][r["case"]]: r for r in notes}
    natural = json.loads((results / "natural.json").read_bytes())
    assert natural["sent"] == len(edits) == len(notes) == 27
    assert natural["counts"]["word.exact"] == 15 and natural["counts"]["phrase.exact"] == 1

    portable = json.loads((results / "portable.json").read_bytes())
    application = pack_native.reader()
    assert application == reader.read_bytes()
    assert sha256(application).hexdigest() == portable["reader_sha256"]
    assets = {"read.pyz": application}
    answers = {name: [] for name in ("before", "after", "ru", "word", "phrase")}
    details = []
    for did, counts in COUNTS.items():
        row, record = originals[did], metrics[did]
        assert row["words"] == record["words"] == 1000
        text = row["text"]
        assert independently_read(reader, text) is None
        files = {"before": (text, None)}
        expected = dict(messages(did))
        for trial, name, arm in (("raw0", "after", "local"), ("ru", "ru", "comparison")):
            data = (folder / f"{did}.{trial}.txt").read_bytes()
            info = record["trials"][trial]
            assert info["ok"] and info["reading"]["copy"]["exact"]
            assert sha256(data).hexdigest() == info["sha256"]
            check_pair(assignment, did, arm, text.encode(), data)
            files[name] = (data.decode(), expected[trial])

        changes = record["trials"]
        details += [
            f"### [{row['title']}]({row['url']}) · {did}",
            "",
            f"[История статьи и авторы](https://ru.wikipedia.org/w/index.php?curid={did}&action=history). "
            f"Число изменений для 32 бит — {changes['raw0']['changes']}, "
            f"для двух букв — {changes['ru']['changes']}.",
            "",
        ]
        for name in ("word", "phrase"):
            change = edits[did][name]
            altered = one(files["after"][0], change, name == "word")
            (result,) = natural["records"][did][name]
            assert result in ("exact", "missing")
            files[name] = (altered, expected["raw0"] if result == "exact" else None)
            details.append(f"* `{name}.txt` — «{change[0]}» → «{change[1]}».")
        details.append("")
        for name, count in zip(answers, counts, strict=True):
            value, msg = files[name]
            assert len(words(value)) == count
            if name != "before":
                verify(reader, value, msg)
            assets[f"{did}/{name}.txt"] = value.encode()
            answer = f"`{msg}`" if msg is not None else "—"
            answers[name].append(f"{answer} ({count})")

    table = [f"| `{name}.txt` | {a} | {b} |" for name, (a, b) in answers.items()]
    assets["README.md"] = "\n".join([INTRO, *table, "", *details, CREDITS]).encode()
    assets["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(assets.items())
    ).encode()
    blob = pack_native.zip_into(assets)
    archive.write_bytes(blob)
    with ZipFile(archive) as packed:
        assert packed.testzip() is None
        assert sorted(packed.namelist()) == sorted(assets)
        assert all(packed.read(name) == data for name, data in assets.items())
    print(sha256(blob).hexdigest(), len(blob), archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "folder", "reader", "archive"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS)
    example(**vars(parser.parse_args()))
