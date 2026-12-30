# Воспроизведение S116

Все действия выполняются из корня проекта в локальном окружении [S90](../meaning_permute/REPRODUCE.md) с Python 3.12.14 и GNU patch. Скрипты не обращаются к сетевым моделям и не пересылают входы. Промежуточные файлы содержат исходные тексты и изменённые строки. Использовать для них отдельный каталог вне Git. Один поток CPU, без GPU. Обозначения путей ниже можно переопределять.

## Исходники и зависимости

- `S84` содержит `corpus.json` и `check.json` из [S84](../abstract_s84/REPRODUCE.md). Для проверки идентичности используются SHA-256 прошлых опытов. Второй файл требуется только для исключения пересечений.
- `WIKI` указывает на `dev.json` [S106](../meaning_studio/PROSE.md), SHA-256 `e013f3be4f43672fe7396d8f5cc9946220e98e20acee2c332cb55a09254324c1`. При наличии исходного parquet `RU10` достаточно выполнить `python -m research.meaning_studio.paragraphs "$RU10" dev "$WIKI"`. Другие части снимка не нужны.
- `UD` содержит русские деревья [SynTagRus r2.16](https://github.com/UniversalDependencies/UD_Russian-SynTagRus/tree/r2.16), лицензия CC BY-NC-SA 4.0, и [GSD r2.16](https://github.com/UniversalDependencies/UD_Russian-GSD/tree/r2.16), аннотация CC BY-SA 4.0. Имена файлов `ru_syntagrus-ud-train-{a,b,c}.conllu`, `ru_gsd-ud-train.conllu`, `ru_{syntagrus,gsd}-ud-{dev,test}.conllu`. Для train и dev поддерживаются также gzip с суффиксом .gz. Test только без сжатия, используется для исключения повторов. Манифесты [обучения](train2.json) и [переноса](transfer.json) фиксируют контрольные суммы. Идентификаторы строк в отчётах переноса содержат номер блока из 25 предложений и индекс в блоке с нуля, после устранения повторов.
- `WASSERMARK_UDPIPE` — каталог модели SynTagRus UD 2.5 из [раннего опыта](../meaning_syntax/README.md). Лицензия весов ограничивает коммерческое применение. `ALT` содержит необязательные для одноанализаторной ветви [модели SlovNet и Navec с контрольными суммами](THIRD.md). Они необходимы для полного воспроизведения широкого поиска и контроля B. Сохранять оригинальные имена файлов из каталогов [синтаксиса и морфологии](https://github.com/natasha/slovnet#syntax) и [векторов](https://github.com/natasha/navec#downloads).
- `S90_PAIRS` — необязательный файл dev_pairs.json из [S90](../meaning_permute/REPRODUCE.md) с SHA-256 `bc3d99e5aa631a418b8c5c96f88f32cf6c1a328abe5b31338993ff2e5c3558a4`. Использовался для части S84. При отсутствии переменной будет запущен повторный разбор. Эталон S90 на энциклопедических фразах всегда строится заново.
- Для повторного вычисления баллов нужны `CT2`, `SPIECE`, `TINY2`, `RANK` из [S90](../meaning_permute/REPRODUCE.md), с теми же ревизиями и весами. Для сопоставления с S120 нужен `RUNTIME` редактора с `parser`, `graph.json`, `tiny2`, `rank.safetensors`, `rut5-ct2` и `spiece.model`. Прямому чтению отчётов и подсчёту показателей с сохранёнными баллами эти дополнительные модели не требуются.

## Получение пар и отчётов

В примере значения `UD`, `S84`, `WIKI`, `WORK`, `ALT` и `WASSERMARK_UDPIPE` уже заданы. Файлы весов и источники в репозиторий не входят. Обновлять пакеты в основной среде не требуется.

~~~bash
export UD S84 WIKI WORK ALT WASSERMARK_UDPIPE
export PYTHONPATH="$ALT:$WASSERMARK_UDPIPE/lib:$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$WORK/tmp" "$ALT"
TMPDIR="$WORK/tmp" python -m pip install --no-deps --no-cache-dir --target "$ALT" \
    slovnet==0.6.0 navec==0.10.0 razdel==0.5.0
R=research/meaning_linearize
bash "$R/reproduce.sh" generate
bash "$R/reproduce.sh" reports
WASSERMARK_ORDER="$WORK/order2.json.gz" WASSERMARK_SLOVNET="$ALT" \
    python -m pytest -q tests/test_meaning_linearize.py
~~~

[Сценарий](reproduce.sh) проверяет выборки, создаёт оба профиля, строит исходную и дополнительные выдачи, удаляет совпадения и пересчитывает точное пересечение с S90. В подпапку `$WORK/reports` копируются сохранённые оценки. [Ранние версии](replay.py) восстанавливаются во временном каталоге по `first.diff`, `fronted.diff` и `train.diff`. Целостность восстановленного кода проверяется до загрузки. Текущий код общего поиска совпадает с алгоритмом второй и третьей версий. Изменения после A относятся только к частному случаю начального обстоятельства.

Сначала сравнить поля `pairs_sha256` манифестов с результатами в каталоге исследования. При повторном запуске могут измениться время, максимальная память, а вследствие этого и хеши входных манифестов в `inputs`. Для вариантов удаления одинаковых строк должны совпасть как строки, так и исходные индексы. Валидация повторной разметки проверяет хеш каждого результата и порядок оценок. Для проверки сохранённых баллов доступны отдельные команды.

~~~bash
export CT2 SPIECE TINY2 RANK RUNTIME
bash "$R/reproduce.sh" rescore
bash "$R/reproduce.sh" reports
bash "$R/reproduce.sh" style
~~~

В `rescore` совпадающие пары получают ранее вычисленные оценки. Смена CPU, версий библиотек, квантования или состава батча может повлиять на последние разряды и пары рядом с порогом. В `style` используются `fast_edits`, `inspect` с `practical=True`, `allowed` и `filtered`. Это отдельное сравнение с [S120](STYLE.md) до финального выбора комбинации. Привязанное к версии редактора дополнение проверяет полные совпадения текстов, включая конкурирующие семейства. Версии модулей записаны в [style.json](style.json). Код `meaning_subject.py` имел SHA-256 `fdafa616ce2adec3170b2e9b7c63eac7aa8cfe3dc28703584a2fe64a812d169d`.

## Новая вычитка

До чтения оценок создать список для нужного запуска, например C. Используется перемешивание с seed 11601. Для разработческих выдач длиннее 450 сначала идут 300 случайных и до 150 лучших по стоимости среди оставшихся. Затем предъявлены все остальные.

~~~bash
out="$WORK/reports"
tag=C-joined
python -m research.meaning_linearize.review "$out/$tag.json" "$WORK/$tag.json" "$WORK/blind.json"
python -m research.meaning_linearize.review "$out/$tag.json" "$WORK/$tag.json" "$WORK/blind.json" \
    --grades "$WORK/new.txt" --output "$WORK/new_grades.json"
~~~

В файле new.txt одна восьмеричная цифра на пару в порядке предъявления. Суммируются 4 за сохранность смысла, 2 за грамматику, 1 за естественность. Пробелы и переводы строк пропускаются. Для переноса уже известных оценок можно добавить при обоих вызовах одинаковые `--prior путь_к_разметке.json`. Чтобы проверить порядок и идентификаторы готовых меток, достаточно вместо new.txt передать `$out/${tag}_grades.json` без флагов `--prior`. Исходные и отредактированные тексты публиковать не требуется.
