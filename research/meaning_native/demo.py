"""Publish a small replay, separate from the editor, with no loaded original or key."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

from scripts import pack_native
from wassermark.meaning_text import words

from .challenge import one
from .experiment import trials
from .panels import lines


def independently_read(reader, marked):
    proc = subprocess.run(
        [sys.executable, "-IS", str(reader)], input=marked.encode(), capture_output=True, timeout=10
    )
    if proc.returncode:
        if "не найдено" not in proc.stderr.decode():
            raise ValueError(proc.stderr.decode())
        return None
    return proc.stdout.decode().removesuffix("\n")


def verify(reader, text, msg):
    assert independently_read(reader, text) == msg
    entered = " ".join(text.upper().replace("Ё", "Е").split())
    assert independently_read(reader, entered) == msg


def example(root, source, archive, reader, results):
    reporting = json.loads((results / "report.json").read_text())
    panel = results / "ratings"
    key = json.loads((panel / "assignment.json").read_text())
    notes = json.loads((panel / "change" / "review.json").read_text())
    corrections = {key["edits"][r["case"]]: r for r in notes}
    public = reporting["review"]["local"]["decisions"]
    rows = {r["id"]: r for r in lines(source)}
    success = {r["id"]: r for r in lines(results / "local.jsonl")}
    assert len(rows) == len(success)
    archive.parent.mkdir(parents=True, exist_ok=True)
    pack_native.write(reader, pack_native.reader())
    assets = {"read.pyz": reader.read_bytes()}
    index = [
        "# Независимое чтение четырёх байтов",
        "",
        "Три прошедших без замечаний примера первой проверки. Они выбраны",
        "после вычитки и не представляют средний результат. Из 40 входов",
        "28 записаны, 20 выдержали проверку существенных дефектов. Из них",
        "только в этих трёх нет и мелких замечаний ИИ-рецензента. Первая",
        "проверка редактора зафиксирована в f2081bb. В последующих версиях",
        "те же данные могут кодироваться другими формулировками.",
        "",
        "## Как проверить",
        "",
        "Распакуйте архив. Откройте каталог с read.pyz в терминале и выполните",
        "",
        "~~~sh",
        "python -I -S read.pyz 7020917/after.txt",
        "~~~",
        "",
        "Вместо python на Windows можно написать py -3.12, на Linux — python3.",
        "Из всей папки достаточно иметь read.pyz и один файл after.txt.",
        "Можно также скопировать только содержимое after.txt в редактор",
        "Wassermark и нажать «Извлечь». Исходная статья и размер не нужны.",
        "В before.txt лежит исходный фрагмент на 1000 слов, after.txt содержит",
        "результат. Ещё два файла получены из after.txt одной редакторской",
        "правкой каждый. Слова считаются по последовательностям букв и цифр.",
        "Восемь HEX-цифр — четыре байта, в том числе возможны нулевые байты.",
        "Это общедоступный способ записи, секретности нет.",
        "",
        "## Примеры",
        "",
    ]
    for did, row in rows.items():
        if not public.get(did, {}).get("clean"):
            continue
        msg = dict(trials(did))["raw0"]
        doc = row["text"]
        marked = (root / (did + ".raw0.txt")).read_text()
        assert len(words(doc)) == 1000
        record = success[did]["trials"]["raw0"]
        assert sha256(marked.encode()).hexdigest() == record["sha256"]
        assert independently_read(reader, doc) is None
        verify(reader, marked, msg)
        index += [
            f"### {row['title']} ({did})",
            "",
            f"Ожидаемое сообщение `{msg}`. В тексте {len(words(marked))} слов.",
            f"Редактор внёс {record['changes']} изменений в исходную статью. ",
            f"[Статья]({row['url']}) · [история и авторы](https://ru.wikipedia.org/w/index.php?curid={did}&action=history).",
            "",
        ]
        for name, value in [("before", doc), ("after", marked)]:
            assets[f"{did}/{name}.txt"] = (value + "\n").encode()
        for mode in ("word", "phrase"):
            change = corrections[did][mode]
            edited = one(marked, change, mode == "word")
            r = independently_read(reader, edited)
            assert r in (None, msg)
            output = "читается" if r == msg else "не читается"
            index += [f"* {mode}.txt — «{change[0]}» → «{change[1]}». Сообщение {output}."]
            assets[f"{did}/{mode}.txt"] = (edited + "\n").encode()
        index.append("")
    index += [
        "## Источник и условия",
        "",
        "Авторы статей русской Википедии. Фрагменты статей,",
        "изменённые версии и правки распространяются по",
        "[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).",
        "[Исходный снимок, 2023-11-01, часть 15](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru).",
        "Исходники читалки находятся внутри read.pyz и в",
        "[репозитории](https://github.com/shalmanau/wassermark).",
        "Проверка фактической верности самих исходных статей не проводилась.",
        "",
    ]
    assets["README.md"] = "\n".join(index).encode()
    assets["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {f}\n" for f, b in sorted(assets.items())
    ).encode()
    pack_native.write(archive, pack_native.zip_into(assets))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(len([k for k in assets if k.endswith("/after.txt")]), "independently checked pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "source", "archive", "reader", "results"):
        p.add_argument(arg, type=Path)
    example(**vars(p.parse_args()))
