# Исходные данные S127, S130, S137 и S138

Архив `wassermark-research-inputs.zip` позволяет повторить запись и чтение на уже подготовленных вариантах редактора. Генерацию вариантов моделью и редакторские оценки он не воспроизводит. В архиве 112 файлов данных, эта инструкция и `SHA256SUMS`. Код, веса моделей, полные корпуса, журналы, ключи и служебные папки в архив не входят.

| Опыт | Файлы | Что сохранено |
|---|---|---|
| S127 | `test.json`, `teacher/wiki-*.json` | 12 отрывков по 4 абзаца и 984 предложенные правки |
| S130 | `testlong.json`, `teacher-long/wiki-*.json` | 6 отрывков по 9 абзацев и 910 предложенных правок |
| S137 | `proofread/*.txt`, `proofread-out/*.txt` | 35 переданных редактору текстов и 35 версий после корректуры |
| S138 | `news138/*.txt`, `requests138/*.txt`, `answers138/*.json` | 8 статей, 7 дословных запросов и 7 исходных ответов |

В попытке 007 для `wiki-4560119` запись E1 не удалась, файлов `007.txt` нет. В исходном запуске S138 программа приняла английский апостроф в `en-6804` за непарную кавычку. Для этой статьи сохранён только текст. Исправление разбора апострофов в более поздних версиях не меняет исторический результат. Оба отказа входят в знаменатели соответствующих опытов.

## Проверка и распаковка

Из корня соответствующей версии репозитория запустите следующие команды в Bash. Здесь ZIP лежит рядом с каталогом репозитория. Переменная `WORK` указывает на новый пустой каталог с абсолютным путём.

```bash
REPO="$(pwd -P)"
ZIP="$REPO/../wassermark-research-inputs.zip"
WORK="$(mktemp -d)"
python research/meaning_teacher/archive.py verify "$ZIP"
python -m zipfile -e "$ZIP" "$WORK"
(cd "$WORK" && sha256sum --check SHA256SUMS)
```

Сборка и проверка ZIP требуют только Python 3.11+ и опубликованных индексов и результатов в репозитории. Команда `verify` проверяет имена и порядок записей, побайтное совпадение с ожидаемыми SHA-256, метаданные статей и состав ZIP. Независимая проверка после распаковки охватывает все 112 файлов данных и `INPUTS.md`. Файл контрольных сумм не включает сам себя. Входы хранятся в UTF-8. Изменение пробелов, переводов строк или нормализации Unicode нарушит проверку.

SHA-256 списка только **112 файлов данных** равна `170915e54297fdf2830eccb7c8cc353b8035b0ff9635bb7cc00ed7c1ac275428`. Это строки `SHA256SUMS` без строки для `INPUTS.md`, включая завершающие переводы строк LF. Сборку из каталога исходных данных можно повторить командой

```bash
python research/meaning_teacher/archive.py build "$WORK" "$WORK/rebuilt.zip"
```

Скрипт выбирает точные имена по индексам экспериментов, проверяет содержимое до записи и не добавляет другие файлы из рабочего каталога. Порядок, атрибуты и время записей ZIP фиксированы. Повторный запуск с тем же результатом допустим. Отличающийся архив по тому же пути не перезаписывается.

## Повтор опытов

Далее нужен Python с зависимостями репозитория из `pyproject.toml`, включая группы `studio` и `research`. Для защиты E1 и E3 требуется `bchlib==2.1.3`. Команды выполняются из корня репозитория без флага `-O`. Используйте отдельную рабочую копию кода для замеров. Некоторые сценарии перезаписывают опубликованные JSON в каталогах `research` и используют кэш предыдущих запусков в `WORK`. Сравнивайте решения и хеши текстов, время исполнения меняется.

### S127 и S130

```bash
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -m research.meaning_teacher.evaluate "$WORK"
python -m research.meaning_teacher.quality "$WORK"
python -m research.meaning_teacher.quality
python -m research.meaning_teacher.long "$WORK"
```

Первая команда читает обе выборки через индексы S106 и создаёт `$WORK/teacher-packets`. Следующие две сверяют результаты S127 и сводят опубликованные оценки. Последняя создаёт `$WORK/long-packets` для S130. Хеши банков правок указаны в поле `input` файлов `research/meaning_teacher/result.json` и `long.json`. Для повторного чтения готовых правок сервис генерации не нужен.

### S137

Быстрая сверка по двум папкам корректуры работает сразу после распаковки, без генерации пакетов. Она сопоставляет случайный порядок с индексом опыта, проверяет исходное чтение, расстояние по словам и ответы после вычитки.

```bash
python -m research.meaning_teacher.archive proofread "$WORK"
```

Для полного повтора сначала выполните S127 и S130. Затем создайте `$WORK/bag` для вариантов E1 и E3 и запустите штатный подсчёт. Он проверяет равенство каждого полученного текста сохранённому входу корректора. Папки `proofread` и `proofread-out` уже заполнены, повторно запускать `prepare` не требуется.

```bash
python -m research.meaning_bag.assay "$WORK"
python -m research.meaning_copyedit.measure "$WORK"
```

Из 36 попыток в одной запись не удалась. После корректуры в четырёх случаях ответ был точным, в 31 случае он отсутствовал. В 33 случаях изменилась последовательность нормализованных слов, из них точный ответ сохранился в двух.

### S138

Шаг `prepare` уже выполнен. Чтобы повторить запись и точное чтение семи сохранённых ответов без сервера и весов модели, используйте локальную проверку. Она сверяет запросы, решения и хеши всех полученных текстов. Отказ до запроса для `en-6804` учитывается отдельно.

```bash
python -m research.meaning_teacher.archive news "$WORK"
```

Для полной проверки через веб-интерфейс штатный `measure` сверяет статьи и запросы, принимает ответы из `answers138` и отправляет итоговый текст на локальный маршрут `/api/reveal`. Нужен запущенный сервер из этой версии проекта. Для стандартного запуска в отдельном терминале укажите абсолютный путь `MODELS` к отдельно подготовленным ресурсам локального редактора. Они нужны также для нового замера `baseline`.

```bash
python -m wassermark.meaning_app --host 127.0.0.1 --port 3000 --models "$MODELS"
```

В терминале с переменной `WORK` выполните

```bash
python -m research.meaning_transfer_news.measure measure "$WORK" 3000
python -m research.meaning_transfer_news.quality
```

Вторая команда использует опубликованный `baseline.json`. Для самостоятельного измерения локального редактора перед ней можно выполнить `python -m research.meaning_transfer_news.measure baseline "$WORK" 3000`. У замороженных ответов ожидаются 195 принятых замен из 198 и 14 успешных передач. Проверка при подготовке архива использовала маршрут чтения FastAPI внутри процесса. Запуск отдельного сервера с весами и новый замер локальной модели в эту проверку не входили.

## Авторы, источники и изменения

### Русская Википедия

Авторы исходных текстов — участники соответствующих статей русской Википедии. Указаны ссылки на статьи и историю правок. Использован [снимок Wikimedia от 1 ноября 2023 года](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru), файл `train-00010-of-00021.parquet`. Согласно описанию снимка в `research/meaning_studio/PROSE.md`, лицензии — [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) и [GFDL](https://www.gnu.org/licenses/fdl.html). Для распространения отрывков и производных текстов здесь используется CC BY-SA 3.0.

Взяты последовательные полные абзацы. Номер статьи в снимке, начало отрывка, число абзацев, URL и хеш текста сохранены в `test.json` и `testlong.json`. Модель предложила замены отдельных оборотов. Для S137 программа применила часть замен, затем ИИ-корректор отредактировал полученные тексты. В таблице приведены номера пар файлов в обеих папках корректуры.

| ID статьи | Статья и история | Обычная запись | С защитой |
|---|---|---|---|
| wiki-4538051 | [Вашингтон, Гровер (младший)](<https://ru.wikipedia.org/wiki/%D0%92%D0%B0%D1%88%D0%B8%D0%BD%D0%B3%D1%82%D0%BE%D0%BD%2C%20%D0%93%D1%80%D0%BE%D0%B2%D0%B5%D1%80%20%28%D0%BC%D0%BB%D0%B0%D0%B4%D1%88%D0%B8%D0%B9%29>) · [история](<https://ru.wikipedia.org/wiki/%D0%92%D0%B0%D1%88%D0%B8%D0%BD%D0%B3%D1%82%D0%BE%D0%BD%2C%20%D0%93%D1%80%D0%BE%D0%B2%D0%B5%D1%80%20%28%D0%BC%D0%BB%D0%B0%D0%B4%D1%88%D0%B8%D0%B9%29?action=history>) | 000.txt | 017.txt |
| wiki-4542480 | [Суриды](<https://ru.wikipedia.org/wiki/%D0%A1%D1%83%D1%80%D0%B8%D0%B4%D1%8B>) · [история](<https://ru.wikipedia.org/wiki/%D0%A1%D1%83%D1%80%D0%B8%D0%B4%D1%8B?action=history>) | 034.txt | 030.txt |
| wiki-4547130 | [Стрибог (хеш-функция)](<https://ru.wikipedia.org/wiki/%D0%A1%D1%82%D1%80%D0%B8%D0%B1%D0%BE%D0%B3%20%28%D1%85%D0%B5%D1%88-%D1%84%D1%83%D0%BD%D0%BA%D1%86%D0%B8%D1%8F%29>) · [история](<https://ru.wikipedia.org/wiki/%D0%A1%D1%82%D1%80%D0%B8%D0%B1%D0%BE%D0%B3%20%28%D1%85%D0%B5%D1%88-%D1%84%D1%83%D0%BD%D0%BA%D1%86%D0%B8%D1%8F%29?action=history>) | 009.txt | 024.txt |
| wiki-4551881 | [Лердам, Келвин](<https://ru.wikipedia.org/wiki/%D0%9B%D0%B5%D1%80%D0%B4%D0%B0%D0%BC%2C%20%D0%9A%D0%B5%D0%BB%D0%B2%D0%B8%D0%BD>) · [история](<https://ru.wikipedia.org/wiki/%D0%9B%D0%B5%D1%80%D0%B4%D0%B0%D0%BC%2C%20%D0%9A%D0%B5%D0%BB%D0%B2%D0%B8%D0%BD?action=history>) | 021.txt | 006.txt |
| wiki-4555919 | [Хеденстад, Вегар](<https://ru.wikipedia.org/wiki/%D0%A5%D0%B5%D0%B4%D0%B5%D0%BD%D1%81%D1%82%D0%B0%D0%B4%2C%20%D0%92%D0%B5%D0%B3%D0%B0%D1%80>) · [история](<https://ru.wikipedia.org/wiki/%D0%A5%D0%B5%D0%B4%D0%B5%D0%BD%D1%81%D1%82%D0%B0%D0%B4%2C%20%D0%92%D0%B5%D0%B3%D0%B0%D1%80?action=history>) | 013.txt | 015.txt |
| wiki-4560119 | [Иностранное участие в гражданской войне в Сирии](<https://ru.wikipedia.org/wiki/%D0%98%D0%BD%D0%BE%D1%81%D1%82%D1%80%D0%B0%D0%BD%D0%BD%D0%BE%D0%B5%20%D1%83%D1%87%D0%B0%D1%81%D1%82%D0%B8%D0%B5%20%D0%B2%20%D0%B3%D1%80%D0%B0%D0%B6%D0%B4%D0%B0%D0%BD%D1%81%D0%BA%D0%BE%D0%B9%20%D0%B2%D0%BE%D0%B9%D0%BD%D0%B5%20%D0%B2%20%D0%A1%D0%B8%D1%80%D0%B8%D0%B8>) · [история](<https://ru.wikipedia.org/wiki/%D0%98%D0%BD%D0%BE%D1%81%D1%82%D1%80%D0%B0%D0%BD%D0%BD%D0%BE%D0%B5%20%D1%83%D1%87%D0%B0%D1%81%D1%82%D0%B8%D0%B5%20%D0%B2%20%D0%B3%D1%80%D0%B0%D0%B6%D0%B4%D0%B0%D0%BD%D1%81%D0%BA%D0%BE%D0%B9%20%D0%B2%D0%BE%D0%B9%D0%BD%D0%B5%20%D0%B2%20%D0%A1%D0%B8%D1%80%D0%B8%D0%B8?action=history>) | 031.txt | 007, отказ |
| wiki-4564658 | [Лука (Мурьянка)](<https://ru.wikipedia.org/wiki/%D0%9B%D1%83%D0%BA%D0%B0%20%28%D0%9C%D1%83%D1%80%D1%8C%D1%8F%D0%BD%D0%BA%D0%B0%29>) · [история](<https://ru.wikipedia.org/wiki/%D0%9B%D1%83%D0%BA%D0%B0%20%28%D0%9C%D1%83%D1%80%D1%8C%D1%8F%D0%BD%D0%BA%D0%B0%29?action=history>) | 001.txt | 003.txt |
| wiki-4569017 | [Рогачёвско-Жлобинская операция](<https://ru.wikipedia.org/wiki/%D0%A0%D0%BE%D0%B3%D0%B0%D1%87%D1%91%D0%B2%D1%81%D0%BA%D0%BE-%D0%96%D0%BB%D0%BE%D0%B1%D0%B8%D0%BD%D1%81%D0%BA%D0%B0%D1%8F%20%D0%BE%D0%BF%D0%B5%D1%80%D0%B0%D1%86%D0%B8%D1%8F>) · [история](<https://ru.wikipedia.org/wiki/%D0%A0%D0%BE%D0%B3%D0%B0%D1%87%D1%91%D0%B2%D1%81%D0%BA%D0%BE-%D0%96%D0%BB%D0%BE%D0%B1%D0%B8%D0%BD%D1%81%D0%BA%D0%B0%D1%8F%20%D0%BE%D0%BF%D0%B5%D1%80%D0%B0%D1%86%D0%B8%D1%8F?action=history>) | 032.txt | 010.txt |
| wiki-4573580 | [Сологуб, Юзеф Антоний](<https://ru.wikipedia.org/wiki/%D0%A1%D0%BE%D0%BB%D0%BE%D0%B3%D1%83%D0%B1%2C%20%D0%AE%D0%B7%D0%B5%D1%84%20%D0%90%D0%BD%D1%82%D0%BE%D0%BD%D0%B8%D0%B9>) · [история](<https://ru.wikipedia.org/wiki/%D0%A1%D0%BE%D0%BB%D0%BE%D0%B3%D1%83%D0%B1%2C%20%D0%AE%D0%B7%D0%B5%D1%84%20%D0%90%D0%BD%D1%82%D0%BE%D0%BD%D0%B8%D0%B9?action=history>) | 016.txt | 029.txt |
| wiki-4579011 | [Джеладзе, Звиад Анзорович](<https://ru.wikipedia.org/wiki/%D0%94%D0%B6%D0%B5%D0%BB%D0%B0%D0%B4%D0%B7%D0%B5%2C%20%D0%97%D0%B2%D0%B8%D0%B0%D0%B4%20%D0%90%D0%BD%D0%B7%D0%BE%D1%80%D0%BE%D0%B2%D0%B8%D1%87>) · [история](<https://ru.wikipedia.org/wiki/%D0%94%D0%B6%D0%B5%D0%BB%D0%B0%D0%B4%D0%B7%D0%B5%2C%20%D0%97%D0%B2%D0%B8%D0%B0%D0%B4%20%D0%90%D0%BD%D0%B7%D0%BE%D1%80%D0%BE%D0%B2%D0%B8%D1%87?action=history>) | 018.txt | 002.txt |
| wiki-4583934 | [Национальный ядерный центр Республики Казахстан](<https://ru.wikipedia.org/wiki/%D0%9D%D0%B0%D1%86%D0%B8%D0%BE%D0%BD%D0%B0%D0%BB%D1%8C%D0%BD%D1%8B%D0%B9%20%D1%8F%D0%B4%D0%B5%D1%80%D0%BD%D1%8B%D0%B9%20%D1%86%D0%B5%D0%BD%D1%82%D1%80%20%D0%A0%D0%B5%D1%81%D0%BF%D1%83%D0%B1%D0%BB%D0%B8%D0%BA%D0%B8%20%D0%9A%D0%B0%D0%B7%D0%B0%D1%85%D1%81%D1%82%D0%B0%D0%BD>) · [история](<https://ru.wikipedia.org/wiki/%D0%9D%D0%B0%D1%86%D0%B8%D0%BE%D0%BD%D0%B0%D0%BB%D1%8C%D0%BD%D1%8B%D0%B9%20%D1%8F%D0%B4%D0%B5%D1%80%D0%BD%D1%8B%D0%B9%20%D1%86%D0%B5%D0%BD%D1%82%D1%80%20%D0%A0%D0%B5%D1%81%D0%BF%D1%83%D0%B1%D0%BB%D0%B8%D0%BA%D0%B8%20%D0%9A%D0%B0%D0%B7%D0%B0%D1%85%D1%81%D1%82%D0%B0%D0%BD?action=history>) | 014.txt | 020.txt |
| wiki-4589044 | [Сборная Санкт-Петербурга по футболу](<https://ru.wikipedia.org/wiki/%D0%A1%D0%B1%D0%BE%D1%80%D0%BD%D0%B0%D1%8F%20%D0%A1%D0%B0%D0%BD%D0%BA%D1%82-%D0%9F%D0%B5%D1%82%D0%B5%D1%80%D0%B1%D1%83%D1%80%D0%B3%D0%B0%20%D0%BF%D0%BE%20%D1%84%D1%83%D1%82%D0%B1%D0%BE%D0%BB%D1%83>) · [история](<https://ru.wikipedia.org/wiki/%D0%A1%D0%B1%D0%BE%D1%80%D0%BD%D0%B0%D1%8F%20%D0%A1%D0%B0%D0%BD%D0%BA%D1%82-%D0%9F%D0%B5%D1%82%D0%B5%D1%80%D0%B1%D1%83%D1%80%D0%B3%D0%B0%20%D0%BF%D0%BE%20%D1%84%D1%83%D1%82%D0%B1%D0%BE%D0%BB%D1%83?action=history>) | 026.txt | 027.txt |
| wiki-4593431 | [Фохт, Иван Фёдорович](<https://ru.wikipedia.org/wiki/%D0%A4%D0%BE%D1%85%D1%82%2C%20%D0%98%D0%B2%D0%B0%D0%BD%20%D0%A4%D1%91%D0%B4%D0%BE%D1%80%D0%BE%D0%B2%D0%B8%D1%87>) · [история](<https://ru.wikipedia.org/wiki/%D0%A4%D0%BE%D1%85%D1%82%2C%20%D0%98%D0%B2%D0%B0%D0%BD%20%D0%A4%D1%91%D0%B4%D0%BE%D1%80%D0%BE%D0%B2%D0%B8%D1%87?action=history>) | 025.txt | 019.txt |
| wiki-4604611 | [Тимаков, Владимир Дмитриевич](<https://ru.wikipedia.org/wiki/%D0%A2%D0%B8%D0%BC%D0%B0%D0%BA%D0%BE%D0%B2%2C%20%D0%92%D0%BB%D0%B0%D0%B4%D0%B8%D0%BC%D0%B8%D1%80%20%D0%94%D0%BC%D0%B8%D1%82%D1%80%D0%B8%D0%B5%D0%B2%D0%B8%D1%87>) · [история](<https://ru.wikipedia.org/wiki/%D0%A2%D0%B8%D0%BC%D0%B0%D0%BA%D0%BE%D0%B2%2C%20%D0%92%D0%BB%D0%B0%D0%B4%D0%B8%D0%BC%D0%B8%D1%80%20%D0%94%D0%BC%D0%B8%D1%82%D1%80%D0%B8%D0%B5%D0%B2%D0%B8%D1%87?action=history>) | 022.txt | 035.txt |
| wiki-4616737 | [Кондрашин, Андрей Кузьмич](<https://ru.wikipedia.org/wiki/%D0%9A%D0%BE%D0%BD%D0%B4%D1%80%D0%B0%D1%88%D0%B8%D0%BD%2C%20%D0%90%D0%BD%D0%B4%D1%80%D0%B5%D0%B9%20%D0%9A%D1%83%D0%B7%D1%8C%D0%BC%D0%B8%D1%87>) · [история](<https://ru.wikipedia.org/wiki/%D0%9A%D0%BE%D0%BD%D0%B4%D1%80%D0%B0%D1%88%D0%B8%D0%BD%2C%20%D0%90%D0%BD%D0%B4%D1%80%D0%B5%D0%B9%20%D0%9A%D1%83%D0%B7%D1%8C%D0%BC%D0%B8%D1%87?action=history>) | 033.txt | 011.txt |
| wiki-4627809 | [Тёмное зеркало (фильм, 1946)](<https://ru.wikipedia.org/wiki/%D0%A2%D1%91%D0%BC%D0%BD%D0%BE%D0%B5%20%D0%B7%D0%B5%D1%80%D0%BA%D0%B0%D0%BB%D0%BE%20%28%D1%84%D0%B8%D0%BB%D1%8C%D0%BC%2C%201946%29>) · [история](<https://ru.wikipedia.org/wiki/%D0%A2%D1%91%D0%BC%D0%BD%D0%BE%D0%B5%20%D0%B7%D0%B5%D1%80%D0%BA%D0%B0%D0%BB%D0%BE%20%28%D1%84%D0%B8%D0%BB%D1%8C%D0%BC%2C%201946%29?action=history>) | 005.txt | 008.txt |
| wiki-4640865 | [Пахомов, Николай Дмитриевич](<https://ru.wikipedia.org/wiki/%D0%9F%D0%B0%D1%85%D0%BE%D0%BC%D0%BE%D0%B2%2C%20%D0%9D%D0%B8%D0%BA%D0%BE%D0%BB%D0%B0%D0%B9%20%D0%94%D0%BC%D0%B8%D1%82%D1%80%D0%B8%D0%B5%D0%B2%D0%B8%D1%87>) · [история](<https://ru.wikipedia.org/wiki/%D0%9F%D0%B0%D1%85%D0%BE%D0%BC%D0%BE%D0%B2%2C%20%D0%9D%D0%B8%D0%BA%D0%BE%D0%BB%D0%B0%D0%B9%20%D0%94%D0%BC%D0%B8%D1%82%D1%80%D0%B8%D0%B5%D0%B2%D0%B8%D1%87?action=history>) | 028.txt | 012.txt |
| wiki-4655781 | [Команда из штата Индиана](<https://ru.wikipedia.org/wiki/%D0%9A%D0%BE%D0%BC%D0%B0%D0%BD%D0%B4%D0%B0%20%D0%B8%D0%B7%20%D1%88%D1%82%D0%B0%D1%82%D0%B0%20%D0%98%D0%BD%D0%B4%D0%B8%D0%B0%D0%BD%D0%B0>) · [история](<https://ru.wikipedia.org/wiki/%D0%9A%D0%BE%D0%BC%D0%B0%D0%BD%D0%B4%D0%B0%20%D0%B8%D0%B7%20%D1%88%D1%82%D0%B0%D1%82%D0%B0%20%D0%98%D0%BD%D0%B4%D0%B8%D0%B0%D0%BD%D0%B0?action=history>) | 023.txt | 004.txt |

### Викиновости

Авторы исходных статей — участники соответствующих языковых разделов Викиновостей. Использован [снимок Fumika/Wikinews-multilingual](https://huggingface.co/datasets/Fumika/Wikinews-multilingual/tree/a77f72fe12cdba09b1d5819876520671706a1529), файл `en_and_linked_multilingual_wikinews-v1.jsonl`. Согласно карточке поставщика, приведённой в `research/abstract_s84/CORPUS.md`, лицензия текстов — [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/). Идентификаторы и ссылки именно этих восьми статей взяты из `research/meaning_transfer_news/index.json`.

Из исходных блоков удалены пустые строки и пробелы по краям, блоки соединены переводом строки. Сохранены полные тексты без заголовков. В запросах статьи включены в поле `source`, а ответы содержат предложенные моделью замены с указанием исходных фрагментов.

| ID статьи | Статья и история |
|---|---|
| en-6804 | [Despite passage of bailout bill, two US states may need loans](<https://en.wikinews.org/wiki/Despite_passage_of_bailout_bill,_two_US_states_may_need_loans>) · [история](<https://en.wikinews.org/wiki/Despite_passage_of_bailout_bill,_two_US_states_may_need_loans?action=history>) |
| en-6806 | [Diamonds: Anglo American to pay US$5.1 billion for 40% of De Beers](<https://en.wikinews.org/wiki/Diamonds:_Anglo_American_to_pay_US$5.1_billion_for_40%25_of_De_Beers>) · [история](<https://en.wikinews.org/wiki/Diamonds:_Anglo_American_to_pay_US$5.1_billion_for_40%25_of_De_Beers?action=history>) |
| en-6813 | [Dubai receives bailout from Abu Dhabi](<https://en.wikinews.org/wiki/Dubai_receives_bailout_from_Abu_Dhabi>) · [история](<https://en.wikinews.org/wiki/Dubai_receives_bailout_from_Abu_Dhabi?action=history>) |
| en-6816 | [East Timor - Australia problematic billion-dollar gas and oil accord](<https://en.wikinews.org/wiki/East_Timor_-_Australia_problematic_billion-dollar_gas_and_oil_accord>) · [история](<https://en.wikinews.org/wiki/East_Timor_-_Australia_problematic_billion-dollar_gas_and_oil_accord?action=history>) |
| ru-6839 | [Европейский союз обращает внимание на возможные нарушения в Windows Vista](<https://ru.wikinews.org/wiki/%D0%95%D0%B2%D1%80%D0%BE%D0%BF%D0%B5%D0%B9%D1%81%D0%BA%D0%B8%D0%B9_%D1%81%D0%BE%D1%8E%D0%B7_%D0%BE%D0%B1%D1%80%D0%B0%D1%89%D0%B0%D0%B5%D1%82_%D0%B2%D0%BD%D0%B8%D0%BC%D0%B0%D0%BD%D0%B8%D0%B5_%D0%BD%D0%B0_%D0%B2%D0%BE%D0%B7%D0%BC%D0%BE%D0%B6%D0%BD%D1%8B%D0%B5_%D0%BD%D0%B0%D1%80%D1%83%D1%88%D0%B5%D0%BD%D0%B8%D1%8F_%D0%B2_Windows_Vista>) · [история](<https://ru.wikinews.org/wiki/%D0%95%D0%B2%D1%80%D0%BE%D0%BF%D0%B5%D0%B9%D1%81%D0%BA%D0%B8%D0%B9_%D1%81%D0%BE%D1%8E%D0%B7_%D0%BE%D0%B1%D1%80%D0%B0%D1%89%D0%B0%D0%B5%D1%82_%D0%B2%D0%BD%D0%B8%D0%BC%D0%B0%D0%BD%D0%B8%D0%B5_%D0%BD%D0%B0_%D0%B2%D0%BE%D0%B7%D0%BC%D0%BE%D0%B6%D0%BD%D1%8B%D0%B5_%D0%BD%D0%B0%D1%80%D1%83%D1%88%D0%B5%D0%BD%D0%B8%D1%8F_%D0%B2_Windows_Vista?action=history>) |
| ru-7007 | [Иран и «шестёрка»: соглашение по ядерной программе](<https://ru.wikinews.org/wiki/%D0%98%D1%80%D0%B0%D0%BD_%D0%B8_%C2%AB%D1%88%D0%B5%D1%81%D1%82%D1%91%D1%80%D0%BA%D0%B0%C2%BB:_%D1%81%D0%BE%D0%B3%D0%BB%D0%B0%D1%88%D0%B5%D0%BD%D0%B8%D0%B5_%D0%BF%D0%BE_%D1%8F%D0%B4%D0%B5%D1%80%D0%BD%D0%BE%D0%B9_%D0%BF%D1%80%D0%BE%D0%B3%D1%80%D0%B0%D0%BC%D0%BC%D0%B5>) · [история](<https://ru.wikinews.org/wiki/%D0%98%D1%80%D0%B0%D0%BD_%D0%B8_%C2%AB%D1%88%D0%B5%D1%81%D1%82%D1%91%D1%80%D0%BA%D0%B0%C2%BB:_%D1%81%D0%BE%D0%B3%D0%BB%D0%B0%D1%88%D0%B5%D0%BD%D0%B8%D0%B5_%D0%BF%D0%BE_%D1%8F%D0%B4%D0%B5%D1%80%D0%BD%D0%BE%D0%B9_%D0%BF%D1%80%D0%BE%D0%B3%D1%80%D0%B0%D0%BC%D0%BC%D0%B5?action=history>) |
| ru-7026 | [Британская энциклопедия защищается](<https://ru.wikinews.org/wiki/%D0%91%D1%80%D0%B8%D1%82%D0%B0%D0%BD%D1%81%D0%BA%D0%B0%D1%8F_%D1%8D%D0%BD%D1%86%D0%B8%D0%BA%D0%BB%D0%BE%D0%BF%D0%B5%D0%B4%D0%B8%D1%8F_%D0%B7%D0%B0%D1%89%D0%B8%D1%89%D0%B0%D0%B5%D1%82%D1%81%D1%8F>) · [история](<https://ru.wikinews.org/wiki/%D0%91%D1%80%D0%B8%D1%82%D0%B0%D0%BD%D1%81%D0%BA%D0%B0%D1%8F_%D1%8D%D0%BD%D1%86%D0%B8%D0%BA%D0%BB%D0%BE%D0%BF%D0%B5%D0%B4%D0%B8%D1%8F_%D0%B7%D0%B0%D1%89%D0%B8%D1%89%D0%B0%D0%B5%D1%82%D1%81%D1%8F?action=history>) |
| ru-7066 | [Microsoft испугала интернет слухами о покупке GitHub](<https://ru.wikinews.org/wiki/Microsoft_%D0%B8%D1%81%D0%BF%D1%83%D0%B3%D0%B0%D0%BB%D0%B0_%D0%B8%D0%BD%D1%82%D0%B5%D1%80%D0%BD%D0%B5%D1%82_%D1%81%D0%BB%D1%83%D1%85%D0%B0%D0%BC%D0%B8_%D0%BE_%D0%BF%D0%BE%D0%BA%D1%83%D0%BF%D0%BA%D0%B5_GitHub>) · [история](<https://ru.wikinews.org/wiki/Microsoft_%D0%B8%D1%81%D0%BF%D1%83%D0%B3%D0%B0%D0%BB%D0%B0_%D0%B8%D0%BD%D1%82%D0%B5%D1%80%D0%BD%D0%B5%D1%82_%D1%81%D0%BB%D1%83%D1%85%D0%B0%D0%BC%D0%B8_%D0%BE_%D0%BF%D0%BE%D0%BA%D1%83%D0%BF%D0%BA%D0%B5_GitHub?action=history>) |
