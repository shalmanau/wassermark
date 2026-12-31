"""S149. Export every S146 attempt with approved, phrase-based alternatives."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).parent
NUMBER = "036cf7c6aea61b1f"
FILENAMES = {"h": "h.txt", "да": "da.txt", NUMBER: "number.txt"}
DEMO = "wiki-4627809"
SNAPSHOT = "https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru"
LICENCE = "https://creativecommons.org/licenses/by-sa/3.0/"
SCORES = ("meaning", "grammar", "style")
OK = {"exact", "corrected"}
MARKS = {"exact": "Т", "corrected": "К", "absent": "—", "conflict": "конфликт",
         "tentative": "?", "wrong": "ошибка"}
LEGEND = """«Т» — точное чтение без коррекции, «К» — с коррекцией, «—» — нет
ответа, «?» — лишь предположение. В столбце «По одной» три раздельные
проверки. В начале, середине и конце текста отдельно заменяли одно
слово на «пример» или «случай». В следующих двух столбцах заменяли
все три слова в одной копии. В последней проверке также оставляли
только слова в нижнем регистре с заменой «ё» на «е».
Эти искусственные изменения проверяют чтение и могут портить смысл."""
SCALE = """Слепой ИИ-рецензент сравнивал исходник и готовый текст, не зная
сообщения и способа отбора. Оценки касаются только новых проблем.
0 означает отсутствие замечаний, 1 — небольшую или спорную проблему,
2 — существенную. Факты по внешним источникам не проверялись."""


def digest(value):
    return sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def ordinary(text):
    return text.replace("\u00a0", " ").replace("\u202f", " ").replace("\t", " ")


def metadata():
    report = json.loads((HERE / "result.json").read_bytes())
    labels = json.loads((HERE / "labels.json").read_bytes())["labels"]
    with (HERE / "ratings.tsv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    ratings = {r["code"]: {**{k: int(r[k]) for k in SCORES}, "details": r["details"]}
               for r in scores}
    assert len(scores) == len(ratings)
    assert set(ratings) == {r["code"] for r in labels if r["code"]}
    selected = {(r["id"], r["message"]): r["code"] for r in labels if r["group"] == "web146"}
    assert len(selected) == 36 and sum(bool(c) for c in selected.values()) == 33
    return report, selected, ratings


def convert(doc, candidates, indices, row):
    from research.meaning_teacher.examples import text_pairs
    from wassermark.meaning_provider import proposals

    source = doc["text"]
    assert indices == sorted(set(indices)) and 0 <= min(indices) <= max(indices) < len(candidates)
    assert len(indices) == row["allowed"] and len(candidates) == row["total"]
    approved = [candidates[i] for i in indices]
    before = dump(approved)
    pairs = json.loads(text_pairs(source, before))
    # A unique occurrence is numbered 1 too. Never retain character offsets.
    for out, edit in zip(pairs, approved, strict=True):
        out.setdefault("occurrence", 1)
        assert out["old"] == source[edit["start"]:edit["end"]]
        assert out["new"] == edit["text"] and out["cost"] == edit["cost"]
    converted = dump(pairs)
    bank = proposals(source, converted.encode())
    assert bank == proposals(source, before.encode())
    assert len(bank.edits) == row["valid"]
    return converted


def reveal(port, text, msg):
    from research.meaning_transfer_news.measure import api

    q = api(port, "reveal", text=text)
    if q.get("ambiguous"):
        return "conflict"
    if q.get("possible"):
        return "tentative"
    if not q["ok"]:
        return "absent"
    if q["message"] != msg:
        return "wrong"
    return "corrected" if q.get("corrected") else "exact"


def changes(port, text, msg):
    from wassermark.meaning_text import WORD_RE, words

    tokens = list(WORD_RE.finditer(text))
    slots = [0, len(tokens) // 2, len(tokens) - 1]
    assert len(set(slots)) == 3

    def change(indices):
        modified = text
        for i in reversed(indices):
            token = tokens[i]
            value = "случай" if token[0].lower() == "пример" else "пример"
            modified = modified[:token.start()] + value + modified[token.end():]
        assert sum(a != b for a, b in zip(words(text), words(modified), strict=True)) == len(indices)
        return modified

    single = [reveal(port, change([i]), msg) for i in slots]
    three = change(slots)
    return dict(positions=[i + 1 for i in slots], single=single,
                three=reveal(port, three, msg), bare_three=reveal(port, " ".join(words(three)), msg))


def demonstration(port, text):
    from wassermark.meaning_text import words

    edited = text
    for before, after in [("известный врач", "известный доктор"),
                          ("точно указать", "точно назвать"), ("Затем Эллиотт", "Далее Эллиотт")]:
        assert edited.count(before) == 1
        edited = edited.replace(before, after, 1)
    assert sum(a != b for a, b in zip(words(text), words(edited), strict=True)) == 3
    return edited, dict(file="da-edited.txt", sha256=digest(edited), read=reveal(port, edited, "да"))


def collect(work, port):
    from research.meaning_studio.frozen import docs
    from research.meaning_transfer_news.measure import api
    from wassermark.meaning_provider import read

    data, labels, ratings = metadata()
    entries = {}
    articles = []
    baseline = {r["id"]: r for r in json.loads((HERE.parent / "meaning_teacher/web.json").read_bytes())}
    for i, (doc, row) in enumerate(zip(docs(work), data["rows"], strict=True), 1):
        name, source = doc["id"], doc["text"]
        long = doc["paragraphs"] == 9
        folder = f"{i:02d}-" + ("long" if long else "short")
        assert name == row["name"] and doc["paragraphs"] == row["paragraphs"]
        raw = (work / ("teacher-long" if long else "teacher") / (name + ".json")).read_bytes()
        assert digest(raw) == baseline[name]["edits"] and digest(source) == baseline[name]["source"]
        pairs = convert(doc, json.loads(raw), data["approved"][name], row)
        entries[folder + "/source.txt"] = source
        entries[folder + "/edits.json"] = pairs
        article = {k: doc[k] for k in ("id", "title", "url", "paragraphs", "words", "sha256")}
        article.update(folder=folder, approved=row["allowed"], valid=row["valid"], trials=[])
        assert [t["message"] for t in row["trials"]] == list(FILENAMES)[:3 if long else 2]
        for ref in row["trials"]:
            msg = ref["message"]
            key = name, msg
            fresh = api(port, "hide", text=source, message=msg, proposals=pairs, hex64=msg == NUMBER)
            assert fresh["ok"] == ref["ok"], (key, fresh["detail"])
            attempt = dict(message=msg, ok=fresh["ok"], detail=fresh["detail"])
            article["trials"].append(attempt)
            if not fresh["ok"]:
                assert "text" not in fresh and key in labels and labels[key] is None
                continue
            original = fresh["text"]
            assert digest(original) == ref["output"], key
            assert reveal(port, original, msg) == "exact"
            assert read(original).method == ref["method"]
            rating = None
            if key in labels:
                code = labels[key]
                assert digest("fbc146" + name + original)[:10] == code
                rating = dict(code=code, **ratings[code])
            else:
                assert long and msg == "h"
            published = ordinary(original)
            assert all(c.isprintable() or c == "\n" for c in published)
            assert not re.search(r"[\u034f\u115f\u1160\u2800\u3164\uffa0]", published)
            assert reveal(port, published, msg) == "exact"
            assert reveal(port, " ".join(published.upper().replace("Ё", "Е").split()), msg) == "exact"
            result = changes(port, published, msg)
            assert [v in OK for v in result["single"]] == ref["single"], key
            filename = FILENAMES[msg]
            entries[folder + "/" + filename] = published
            attempt.update(file=filename, method=ref["method"], edits=ref["edits"],
                           raw_sha256=digest(original), sha256=digest(published),
                           rating=rating, **result)
            if name == DEMO and msg == "да":
                assert ref["method"] == "E3" and all(rating[k] == 0 for k in SCORES)
                edited, check = demonstration(port, published)
                entries[folder + "/" + check["file"]] = edited
                article["demo"] = check
        articles.append(article)
        print(folder, name, [t.get("method", "refused") for t in article["trials"]], flush=True)
    return entries, articles


def clean(rating):
    return rating is not None and not any(rating[k] for k in SCORES)


def per_article(article):
    title = article["title"]
    url = article["url"]
    table, refusals, comments = [], [], []
    for trial in article["trials"]:
        msg = trial["message"]
        if not trial["ok"]:
            table.append(f"| Отказ | `{msg}` | — | — | — | — | — |")
            refusals.append(f"Для `{msg}` файл результата отсутствует. {trial['detail']}")
            continue
        file = trial["file"]
        marks = " ".join(MARKS[s] for s in trial["single"])
        table.append(f"| [{file}]({file}) | `{msg}` | {trial['method']} | {trial['edits']} | "
                     f"{marks} | {MARKS[trial['three']]} | {MARKS[trial['bare_three']]} |")
        score = trial["rating"]
        if score is None:
            comments.append(f"**{file}** проверяли только технически. Слепой оценки нет.")
        else:
            note = "Замечаний нет." if clean(score) else score["details"]
            comments.append(f"**{file}** · `{score['code']}` · смысл {score['meaning']}, "
                            f"грамматика {score['grammar']}, стиль {score['style']}.\n\n{note}")
    if article.get("demo"):
        demo = article["demo"]
        assert demo["read"] == "corrected"
        comments.append(f"""**[da-edited.txt](da-edited.txt)** — дополнительная копия da.txt.
В ней заменили «известный врач» на «известный доктор»,
«точно указать» на «точно назвать» и «Затем Эллиотт» на «Далее Эллиотт».
Приложение восстановило «да» с коррекцией. Эту копию рецензент не видел.""")
    return f"""# {title}

[Общий указатель](../README.md) · [Исходник](source.txt) · [Одобренные варианты](edits.json)

| Слов в исходнике | Одобрено вариантов | Из них принято программой |
| ---: | ---: | ---: |
| {article['words']} | {article['approved']} | {article['valid']} |

Применяйте список только к исходнику из этой папки. Варианты
могут пересекаться и менять смысл при совместном использовании.
Перечитайте готовую версию.

## Запись и чтение

| Файл | Сообщение | Режим | Правок | По одной | Три сразу | Три без пунктуации |
| --- | --- | --- | ---: | --- | --- | --- |
{chr(10).join(table)}

{chr(10).join(refusals) + chr(10) if refusals else ''}
После загрузки edits.json в приложение все успешные записи совпали
с S146 побайтно до замены неразрывных пробелов на обычные.

{LEGEND}

Режим B не исправляет замену. A допускает изменение внутри одной группы
слов при сохранении границ предложений. E1, E2 и E3 рассчитаны на одну,
две и три замены слов соответственно. При конфликте чтение может не состояться.

## Оценка редакции

{SCALE}

{(chr(10) * 2).join(comments)}

## Источник

Авторы — участники статьи [«{title}»](<{url}>) русской Википедии.
[История правок](<{url}?action=history>) · [Снимок от 1 ноября 2023 года]({SNAPSHOT}) ·
[CC BY-SA 3.0]({LICENCE}).

Взяты последовательные абзацы. В производных текстах изменены
формулировки и некоторые пробелы. Исходник и адаптации распространяются
на условиях CC BY-SA 3.0.
""".replace("\n\n\n", "\n\n")


def summary(articles):
    attempts = [t for a in articles for t in a["trials"]]
    accepted = [t for t in attempts if t["ok"]]
    rated = [t["rating"] for t in accepted if t["rating"]]
    assert len(articles) == 18 and len(attempts) == 42 and len(accepted) == 39 and len(rated) == 33
    assert [a["id"] for a in articles if "demo" in a] == [DEMO]
    labels = json.loads((HERE / "labels.json").read_bytes())["labels"]
    baseline = [r for r in labels if r["group"] == "web140"]
    _, _, ratings = metadata()
    return dict(articles=len(articles), approved=sum(a["approved"] for a in articles),
                valid=sum(a["valid"] for a in articles), attempts=len(attempts), written=len(accepted),
                different_spaces=sum(t["sha256"] != t["raw_sha256"] for t in accepted),
                rated=len(rated), clean=sum(clean(r) for r in rated),
                issues={k: sum(bool(r[k]) for r in rated) for k in SCORES},
                original_rated=sum(bool(r["code"]) for r in baseline),
                original_clean=sum(clean(ratings.get(r["code"])) for r in baseline),
                single=dict(Counter(v for t in accepted for v in t["single"])),
                three=dict(Counter(t["three"] for t in accepted)),
                bare_three=dict(Counter(t["bare_three"] for t in accepted)))


def badge(t):
    if not t["ok"]:
        return "отказ"
    rating = t["rating"]
    mark = "нет оценки" if not rating else "без замечаний" if clean(rating) else "замечания"
    return t["method"] + " · " + mark


def guide(articles, totals):
    links = []
    for i, article in enumerate(articles, 1):
        cells = [badge(t) for t in article["trials"]]
        if len(cells) == 2:
            cells.append("не ставили")
        links.append(f"| [{i:02} · {article['title']}]({article['folder']}/README.md) | "
                     + " | ".join(cells) + " |")
    # Keep the examples and the interpretation tied to this particular frozen run.
    assert articles[3]["folder"] == "04-short" and clean(articles[3]["trials"][1]["rating"])
    assert articles[15]["demo"]["read"] == "corrected"
    assert clean(articles[12]["trials"][2]["rating"]) and articles[17]["trials"][2]["method"] == "A"
    assert totals["clean"] == 16 and totals["original_clean"] == 2
    assert totals["issues"] == {"meaning": 0, "grammar": 1, "style": 16}
    assert totals["single"] == {"corrected": 82, "exact": 2, "absent": 33}
    assert totals["three"] == totals["bare_three"] == {"corrected": 11, "absent": 28}
    return f"""# Wassermark. Тексты с проверенными вариантами правок

## С чего начать

В приложении вставьте **только текст из файла** в поле «Текст».
Нажмите «Извлечь». Поле «Сообщение» оставьте пустым. Для чтения
не нужны исходник, модель, JSON или указание размера.

- **Короткий пример.** В [04-short/da.txt](04-short/da.txt) спрятано «да».
  У рецензента не было замечаний. В этом же отрывке можно проверить
  [латинскую h](04-short/h.txt).
- **Три изменения.** Сравните [16-long/da.txt](16-long/da.txt) и
  [16-long/da-edited.txt](16-long/da-edited.txt). Во втором файле
  заменены сразу три слова. В обоих читается «да», во втором — с коррекцией.
  [Какие слова изменились](16-long/README.md).
- **Номер.** Из [13-long/number.txt](13-long/number.txt) извлекается
  `{NUMBER}`. У рецензента не было замечаний, но номер потерялся
  во всех трёх раздельных проверках. [Тот же номер в другом тексте](18-long/number.txt)
  выдержал каждую из трёх раздельных замен. Здесь есть замечание по стилю.

## Как повторить запись

1. Скопируйте весь **source.txt** из выбранной папки в поле «Текст».
   Сохраните абзацы, пунктуацию и пробелы исходника. В папках 03, 14 и 18
   при замене неразрывных пробелов на обычные теряется часть вариантов.
2. Откройте «Варианты от своей модели», нажмите «Загрузить JSON»
   и выберите **edits.json** из той же папки. Это возможные варианты
   формулировок без сообщения. Загружать модель для этого способа не нужно.
3. Введите `h` или `да` и нажмите «Спрятать». Для номера из 16
   шестнадцатеричных цифр выберите «64 бита · HEX». Можно попробовать
   свою строку. Если ей не хватит места, приложение сохранит исходник.

**Меняете исходник — подготовьте новые варианты.** Прежняя правка может
вернуть удалённое имя или исказить содержание. Смысл и стиль результата
всегда проверяйте сами. Сообщение не шифруется. Файлы с расширением
`.txt` и `.json` записаны в UTF-8.

## Все 18 статей

Первые 12 отрывков содержат четыре абзаца, остальные шесть — девять.
Ссылка на статью ведёт к её файлам, источнику, замечаниям и результатам
проверок. В отдельной попытке записывали только одно сообщение.
В коротких отрывках задачу с номером не ставили.

| Статья | h | да | 64 бита |
| --- | --- | --- | --- |
{chr(10).join(links)}

**B** не исправляет замену, **A** допускает изменение внутри одной
группы слов при сохранении границ. **E1, E2 и E3** рассчитаны на
замену одного, двух и трёх слов соответственно. Любой конфликт разных
уверенных ответов приводит к отказу.

## Результаты и ограничения

ИИ-редактор подготовил предложения по исходнику. Другой ИИ-рецензент
одобрил {totals['approved']} вариант, не зная сообщения. Автоматическую
проверку прошли {totals['valid']}. Во всех 42 попытках использовали прежние статьи
и сообщения S146. Все 39 успешных выдач совпали с S146 до замены
неразрывных пробелов на обычные. Три отказа тоже воспроизвелись.
При повторном чтении всех 39 файлов получены точные сообщения.

- В **84 из 117** отдельных проверок с заменой одного слова сообщение
  сохранилось. Ещё в 33 случаях ответа не было.
- При **трёх одновременных заменах** точное чтение с коррекцией получили
  в **11 из 39** текстов. При дополнительном снятии пунктуации результат
  тот же. Успех E2 сверх двух замен относится только к этим словам и местам.
  Проверку с тремя правками в отрывке о фильме провели отдельно.
- В 36 сопоставимых попытках с одобренными вариантами получили **16
  передач без замечаний**. До отбора тот же слепой рецензент отметил
  2 такие версии из 36. В расчёт входят и отказы. В новой группе вычитано
  33 результата. Из них 16 имели замечания только к стилю, один — к
  грамматике. Шесть длинных передач h проверяли только технически.
  Сравнение относится к этим статьям и одному ИИ-рецензенту.

Все 42 попытки и контрольные суммы записаны в [checks.json](checks.json).
Файл [SHA256SUMS](SHA256SUMS) позволяет сверить распакованные файлы.
Исходники взяты из [снимка русской Википедии]({SNAPSHOT}).
Их авторы — участники соответствующих статей. Тексты и подготовленные
адаптации распространяются по [CC BY-SA 3.0]({LICENCE}).
Ссылки на историю правок и сведения об изменениях есть в каждой папке.
"""


def assemble(entries, articles):
    totals = summary(articles)
    for article in articles:
        entries[article["folder"] + "/README.md"] = per_article(article)
    entries["README.md"] = guide(articles, totals)
    entries["checks.json"] = dump(dict(series="S149", reference="S146", summary=totals, articles=articles))
    return entries


def verify(folder):
    """Check all distributed files against the frozen results. No model or server."""
    archive = folder.with_suffix(".zip")
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        paths = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        assert len(paths) == len(bundle.namelist()) and paths == set(bundle.namelist())
        entries = {}
        for name in paths:
            raw = (folder / name).read_bytes()
            assert raw == bundle.read(name)
            entries[name] = raw.decode("utf-8")
    assert entries["SHA256SUMS"] == "".join(
        f"{digest(entries[name])}  {name}\n" for name in sorted(paths - {"SHA256SUMS"}))
    refs, labels, ratings = metadata()
    data = json.loads(entries["checks.json"])
    assert data["series"] == "S149" and data["reference"] == "S146"
    articles = data["articles"]
    assert data["summary"] == summary(articles)
    assert guide(articles, data["summary"]) == entries["README.md"]
    expected = {"README.md", "SHA256SUMS", "checks.json"}
    for a, old in zip(articles, refs["rows"], strict=True):
        ident, prefix = a["id"], a["folder"] + "/"
        assert ident == old["name"] and a["paragraphs"] == old["paragraphs"]
        expected.update(prefix + name for name in ["README.md", "edits.json", "source.txt"])
        assert entries[prefix + "README.md"] == per_article(a)
        source = entries[prefix + "source.txt"]
        assert digest(source) == a["sha256"]
        changeset = json.loads(entries[prefix + "edits.json"])
        assert len(changeset) == a["approved"] == len(refs["approved"][ident])
        assert a["valid"] == old["valid"]
        for pair in changeset:
            assert set(pair) == {"old", "new", "occurrence", "cost"} and pair["old"] in source
            assert type(pair["occurrence"]) is int and pair["occurrence"] >= 1
            assert 1 <= pair["cost"] <= 3
        for t, ref in zip(a["trials"], old["trials"], strict=True):
            assert (t["message"], t["ok"]) == (ref["message"], ref["ok"])
            key = ident, t["message"]
            if not t["ok"]:
                assert "file" not in t and key in labels and labels[key] is None
                continue
            assert t["file"] == FILENAMES[t["message"]]
            expected.add(prefix + t["file"])
            text = entries[prefix + t["file"]]
            assert t["raw_sha256"] == ref["output"] and digest(text) == t["sha256"]
            assert ordinary(text) == text
            assert t["method"] == ref["method"] and t["edits"] == ref["edits"]
            assert [v in OK for v in t["single"]] == ref["single"]
            if key in labels:
                code = labels[key]
                assert t["rating"] == dict(code=code, **ratings[code])
            else:
                assert a["paragraphs"] == 9 and t["message"] == "h" and t["rating"] is None
        if "demo" in a:
            path = prefix + a["demo"]["file"]
            expected.add(path)
            assert digest(entries[path]) == a["demo"]["sha256"]
            pairs = zip(entries[prefix + "da.txt"].split(), entries[path].split(), strict=True)
            assert sum(x != y for x, y in pairs) == 3
    assert paths == expected
    for name in paths:
        if name.endswith(".md"):
            for target in re.findall(r"\]\(([^)]+)\)", entries[name]):
                if not target.startswith(("https://", "<https://")):
                    assert (folder / name).parent.joinpath(target).is_file()
    print(len(paths), "files verified", digest(archive.read_bytes()), flush=True)


def publish(entries, articles, folder):
    from research.meaning_transfer_long.archive import pack

    files = assemble(entries, articles)
    archive = folder.with_suffix(".zip")
    if folder.exists() and archive.exists():
        verify(folder)
        if all((folder / name).read_bytes() == text.encode() for name, text in files.items()):
            return
        raise FileExistsError("different saved version, choose a new destination")
    if archive.exists() or (folder.exists() and any(folder.iterdir())):
        raise FileExistsError("choose a new destination")
    folder.mkdir(exist_ok=True, parents=True)
    pack(files, archive)
    for name, value in files.items():
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value.encode("utf-8"))
    verify(folder)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O so validation is enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    build = modes.add_parser("build")
    build.add_argument("work", type=Path)
    build.add_argument("folder", type=Path)
    build.add_argument("--port", type=int, default=3033)
    check = modes.add_parser("check")
    check.add_argument("folder", type=Path)
    options = parser.parse_args()
    if options.action == "check":
        verify(options.folder)
    else:
        publish(*collect(options.work, options.port), options.folder)
