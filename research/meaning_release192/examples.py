"""Reproduce the two demo inputs with the local public interface and verify the bytes."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import build_opener, ProxyHandler, Request

from research.meaning_native.demo import independently_read, verify
from research.meaning_native.panels import lines
from research.meaning_native.challenge import one
from research.meaning_precision.confirmation import messages
from scripts.pack_native import reader, write, zip_into
from wassermark.meaning_text import words

ROOT = Path(__file__).parent


def run(url, article_list, app, out):
    session = build_opener(ProxyHandler({}))
    assert reader() == app.read_bytes()
    assets = {"read.pyz": app.read_bytes()}

    def post(mode, **fields):
        req = Request(url+"/api/"+mode, data=json.dumps(fields).encode(),
                      headers={"Content-Type": "application/json", "X-Wassermark": "1"})
        with session.open(req, timeout=100) as response:
            return json.load(response)

    def send(text, message, key, digest):
        assert len(words(text)) == 1000 and independently_read(app, text) is None
        r = post("hide", text=text, message=message, **({"hex32": True} if key=="raw" else {}))
        assert r["ok"], r["detail"]
        doc = r["text"]
        assert sha256(doc.encode()).hexdigest() == digest
        assert post("reveal", text=doc)["message"] == message
        verify(app, doc, message)
        assets[key+"/before.txt"] = text.encode()
        assets[key+"/after.txt"] = doc.encode()
        print(key, message, len(words(text)), len(words(doc)), len(r["changes"]), flush=True)
        return doc

    sample = ROOT.parent/"meaning_original191"
    report = json.loads((sample/"writer192/report.json").read_bytes())
    original = (sample/"input.txt").read_text()
    plain = send(original, "да", "letters", report["letters"]["digest"])
    send(original, "test", "test", report["text"]["digest"])
    i = "5360378"
    cover = next(r for r in lines(article_list) if r["id"] == i)
    stats = next(r for r in lines(ROOT/"wiki.jsonl") if r["id"] == i)
    message = dict(messages(i))["raw0"]
    raw = send(cover["text"], message, "raw", stats["trials"]["raw0"]["sha256"])
    assignment = json.loads((ROOT/"edits/assignment.json").read_bytes())["edits"]
    record = next(r for r in json.loads((ROOT/"edits/change/review.json").read_bytes())
                  if assignment[r["case"]] == i)
    for k in ("word", "phrase"):
        text = one(raw, record[k], k == "word")
        assert independently_read(app, text) == (message if k == "word" else None)
        assets["raw/"+k+".txt"] = text.encode()
    assets["README.md"] = f"""# Четыре байта в тысяче слов

Распакуйте архив. Вставьте содержимое любого after.txt в редактор и нажмите
«Извлечь». В терминале можно проверить без установки библиотек.

~~~sh
python3 -IS read.pyz letters/after.txt
python3 -IS read.pyz test/after.txt
python3 -IS read.pyz raw/after.txt
~~~

На Windows вместо python3 подойдёт py -3.12. Файл before.txt нужен только
для сравнения. Ни читатель, ни текст не загружают материалы из сети.

* letters — «да», две буквы, 4 байта UTF-8. Исходная статья о параллаксе
  создана отдельным ИИ-агентом до опыта, ровно 1 000 слов. Шесть изменений.
* test — «test», четыре байта, в той же статье. 16 изменений.
* raw — {message}, произвольные 32 бита в виде восьми цифр HEX. 11 изменений.
  В word.txt сообщение читается после одной замены. В phrase.txt не читается.
  Тексты и форматы для чтения указывать не нужно.

Для записи выберите исходник before.txt. Для восьми цифр выберите «32 бита · HEX».
Фиксированное 00fe4182 в статье о параллаксе не поместилось. Успешный
пример с бароном Моубреем выбран специально после вычитки и не представляет
среднюю вероятность записи. Это стеганография без шифрования.

Источник raw — участники [русской Википедии]({cover["url"]}),
[авторы и история](https://ru.wikipedia.org/w/index.php?curid={i}&action=history).
Фрагмент и его изменённые версии raw распространяются по
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Снимок 20231101.ru, часть 12. Остальные материалы и источники —
[Wassermark](https://github.com/shalmanau/wassermark/tree/main/research/meaning_release192).
""".encode()
    assets["SHA256SUMS"] = "".join(f"{sha256(b).hexdigest()}  {f}\n"
                                    for f,b in sorted(assets.items())).encode()
    write(out/"wassermark-check.zip", zip_into(assets))
    for name, value in (("before", original), ("example", plain), ("32bit", raw)):
        (out/f"wassermark-{name}.txt").write_text(value)


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:]))
