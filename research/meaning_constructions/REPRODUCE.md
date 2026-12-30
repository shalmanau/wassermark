# Воспроизведение S96

Все команды запускаются из корня проекта. Подойдёт окружение [синтаксической серии](../meaning_syntax/README.md) с Python 3.12, pymorphy3 2.0.6, pymorphy3-dicts-ru 2.4.417150.4580142 и ufal.udpipe 1.4.0.1. Для извлечения опор понадобится ещё pyarrow. Используем русский UDPipe модели SynTagRus UD 2.5. [Лицензия весов](https://ufal.mff.cuni.cz/udpipe/1/models) ограничивает коммерческое применение. Программа не загружает файлы по сети.

В переменной `WORK` укажите каталог вне Git, в `S84` — каталог с файлами `corpus.json` и `check.json` по [инструкции S84](../abstract_s84/REPRODUCE.md). Условия распространения и атрибуция исходных статей даны в [S84](../abstract_s84/CORPUS.md) и [S84-R2](../abstract_s84/REPLICATION.md). Для `TRAIN` понадобится локальный файл train-00000-of-00001.parquet из [описанной ревизии](PLAN.md) NMT-Leipzig. В `SPANS` укажите путь к таблице [S87](../meaning_lab/mine.py). Тексты предложений, варианты и полная перемешанная подборка хранятся только в `WORK`.

## Извлечение опор

~~~bash
R=research/meaning_constructions
export WASSERMARK_UDPIPE=/path/to/udpipe-models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
mkdir -p "$WORK"
python -m research.meaning_constructions.evidence "$TRAIN" "$SPANS" "$WORK/evidence.json"
python -m research.meaning_constructions.frames "$TRAIN" "$WORK/frames.json"
python -m research.meaning_constructions.governors "$TRAIN" "$WORK/governors.json"
for f in evidence frames governors; do cmp "$R/$f.json" "$WORK/$f.json"; done
~~~

Файл `governors.json` фиксирует первый порог управляющих глаголов. После расширения извлечения тот же результат воспроизводится как подмножество `frames.json`. Чтобы проверить порог без обработки train, достаточно оставить элементы `frames["verbs"]`, у которых одновременно `x_plain >= 20` и `x_prep >= 20`.

## Подготовка переноса

Берём исходники [UD Russian GSD](https://github.com/UniversalDependencies/UD_Russian-GSD/tree/r2.16) (аннотация CC BY-SA 4.0) и [UD Russian SynTagRus](https://github.com/UniversalDependencies/UD_Russian-SynTagRus/tree/r2.16) (CC BY-NC-SA 4.0). Указания по авторам, источникам и правам в соответствующих README и LICENSE. Снимки не входят в репозиторий. Путь к файлам `ru_gsd-ud-test.conllu` и `ru_syntagrus-ud-test.conllu` задаёт `UD`. Выборка проверяет SHA-256 исходных файлов и не использует размеченные деревья. Поле line_indexes содержит номера строк с нуля.

~~~bash
python -m research.meaning_constructions.transfer "$UD" "$S84/corpus.json" "$WORK/transfer_corpus.json"
python -m research.meaning_constructions.extra "$UD" "$S84/corpus.json" "$S84/check.json" "$WORK/extra_corpus.json"
python -m pytest -q tests/test_meaning_constructions.py tests/test_meaning_syntax.py tests/test_meaning_permute.py
~~~

Ожидаемый SHA-256 `transfer_corpus.json` — `917b666912aaa4e46b597ed2d68dc5fa379faa9410ea95d19fc9d0d56afe6152`. Ожидаемый SHA-256 дополнительной выборки — `907b9f85b2d307f47d327d3dbc6f89f36d0581e07e6222240d050d5cfcfedf6a`. Проверки в pilot.py также требуют точного соответствия исходных файлов S84.

## Пересчёт разметки

~~~bash
for key in dev old transfer extra; do
    case "$key" in
        dev) source_file="$S84/corpus.json" ;;
        old) source_file="$S84/check.json" ;;
        transfer|extra) source_file="$WORK/${key}_corpus.json" ;;
    esac
    python -m research.meaning_constructions.pilot "$source_file" "$WORK/$key.json" "$WORK/${key}_pairs.json" "$WORK/${key}_blind.json"
    python -m research.meaning_constructions.review "$WORK/$key.json" "$WORK/${key}_pairs.json" "$R/${key}_grades.json" "$WORK/${key}_review.json"
    cmp "$R/${key}_review.json" "$WORK/${key}_review.json"
done
python -m research.meaning_constructions.increments "$WORK" "$WORK/increments.json"
cmp "$R/increments.json" "$WORK/increments.json"
~~~

В отчёте запуска сверять поля docs, counts и pairs_sha256. Значения времени и памяти зависят от окружения. Идентификатор содержит документ, индекс предложения и порядковый номер пары в документе. Нумерация с нуля. В перемешанной подборке (seed 9601) нет названий правил и цены. Для независимой вычитки передайте вместо файла grades текст с одним восьмеричным разрядом на пару в этом порядке. Сложите 4 за сохранённый смысл, 2 за грамматику и 1 за естественность. Аргумент `--save-labels` запишет оценки и SHA-256 изменённой строки. Метрики с чужой вычиткой могут отличаться.

## Промежуточные версии

[История](dev/history.json) фиксирует все семь запусков на первом корпусе и четыре на втором. Воспроизведение раннего кода выполняется в отдельном каталоге. Установка проекта должна допускать приоритет PYTHONPATH. В примере восстанавливается четвёртая версия, первая с дополнительным корпусом S84-R2. Для другой версии измените последовательность обратных патчей и ключ v4.

~~~bash
mkdir -p "$WORK/pre"
cp -R src/wassermark "$WORK/pre/"
for n in 6 5 4; do
    patch "$WORK/pre/wassermark/meaning_constructions.py" < "$R/dev/v$n.diff"
done
sha256sum "$WORK/pre/wassermark/meaning_constructions.py"
PYTHONPATH="$WORK/pre:${PYTHONPATH:-}" python -m research.meaning_constructions.pilot "$S84/check.json" "$WORK/v4.json" "$WORK/v4_pairs.json" "$WORK/v4_blind.json"
python -c 'import json,sys; print(json.load(open(sys.argv[1]))["v4"]["s84r2"]["grades"])' "$R/dev/history.json" > "$WORK/v4.txt"
python -m research.meaning_constructions.review "$WORK/v4.json" "$WORK/v4_pairs.json" "$WORK/v4.txt" "$WORK/v4_review.json"
~~~

Восстановление исходников в обратном порядке проверялось побайтово для каждой версии. Оценки повторных пар перенесены по совпадению обеих текстовых строк. Поля grades относятся к прежнему порядку перемешивания соответствующей версии.
