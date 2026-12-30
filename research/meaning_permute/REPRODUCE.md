# Воспроизведение S90

Использовались Python 3.12.14, ufal.udpipe 1.4.0.1, torch 2.8.0+cpu, transformers 4.57.6, sentencepiece 0.2.3, ctranslate2 4.9.5, llama-cpp-python 0.3.38, NumPy 2.3.5 и SciPy 1.17.0. Все запуски локальные, без GPU, по одному вычислительному потоку. Процедуры вызова моделей не загружают веса из сети.

- Веса и лицензия UDPipe 2.5 описаны в [строгом опыте](../meaning_syntax/README.md). Ограничение CC BY-NC-SA препятствует свободному коммерческому применению этих весов.
- Ревизия и контрольные суммы RuCoLA в [плане](PLAN.md), ruT5 и Qwen3 — в [дополнении](ITERATION.md). Для ruT5 использовать [исходные веса](../rewriting/weights.json) и [конверсию CTranslate2](../meaning_lab/RESULTS.md). Для [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) нужен вариант Q8_0. Для [S93](../meaning_ranking/PLAN.md) требуются базовая RuBERT-tiny2 и весовой файл обученной головы. Перед повторным обучением проверьте доступность точного файла. При его отсутствии все отчёты из уже подсчитанных оценок воспроизводятся без весов классификатора. Конвертация и пересчёт на ином CPU могут изменить последние разряды или результаты у порога.
- [Корпус переноса](CORPUS.md) формируется по [инструкции S84](../abstract_s84/REPRODUCE.md) из того же снимка после удаления S84 и S84-R2. Названия файлов в `S84` — `corpus.json` и `check.json`, в `SNAPSHOT` укажите JSONL. В `WORK` хранятся полные пары и статьи. Хранить этот каталог вне Git. Пути `RUCOLA`, `CT2`, `SPIECE`, `GGUF`, `TINY2`, `RANK` ведут соответственно в каталог RuCoLA, каталог CTranslate2 для ruT5, файл spiece.model, файл GGUF, каталог RuBERT-tiny2 и файл rank.safetensors.
- Результаты ранжирования и проверки в каталоге исследования не содержат полных текстов. Файлы `*_grades.json` привязаны к SHA-256 изменённой строки. Начальный индекс предложения и индекс правки в `id` считаются с нуля. Каждая пара оценок задаёт исходную и изменённую форму, для ruT5 это log P(x|y) и log P(y|x). Первые и переносные оценки зависят от своих версий генератора.

## Сбор пар

Запуск из корня проекта. Пакет с установленным исходным кодом должен допускать приоритет `PYTHONPATH` для копии ранней версии.

~~~bash
export WASSERMARK_UDPIPE=/path/to/udpipe-models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
R=research/meaning_permute
mkdir -p "$WORK/pre"
cp -R src/wassermark "$WORK/pre/"
patch "$WORK/pre/wassermark/meaning_permute.py" < "$R/first.diff"
PYTHONPATH="$WORK/pre:${PYTHONPATH:-}" python -m research.meaning_permute.pilot "$S84/corpus.json" "$WORK/first.json" "$WORK/first_pairs.json"
python -m research.meaning_permute.pilot "$S84/corpus.json" "$WORK/dev.json" "$WORK/dev_pairs.json"
python -m research.meaning_permute.fresh "$S84" "$SNAPSHOT" "$WORK/fresh.json"
python -m research.meaning_permute.pilot "$WORK/fresh.json" "$WORK/transfer.json" "$WORK/transfer_pairs.json"
python -m pytest -q tests/test_meaning_permute.py tests/test_meaning_syntax.py
~~~

Проверять SHA-256 файла с парами и количества в отчётах. Время и максимальная память зависят от нагрузки. На этом CPU повторный разбор второй версии на S84 занял 68,65 CPU-с, на переносе 66,52 CPU-с. Максимальная резидентная память разбора около 346 МиБ. На переносе для 535 уникальных русских строк RuCoLA сообщила 42,67 с, ранжировщик S93 для 436 пар — 5,72 с, оба без загрузки. Локальный ruT5 для 436 пар занял около 197 с по часам с проверкой файлов, из них примерно 40 с процесс был приостановлен на время других проверок. Показатели не служат сравнением скоростей моделей.

## Пересчёт оценок моделей

~~~bash
python -m research.meaning_permute.score "$RUCOLA" "$WORK/first_pairs.json" "$WORK/first_rucola.json"
python -m research.meaning_permute.fluency "$WORK/first_pairs.json" "$WORK/first_t5.json" "$CT2" --tokenizer "$SPIECE" --sample
python -m research.meaning_permute.fluency "$WORK/first_pairs.json" "$WORK/first_qwen.json" "$GGUF" --sample
python -m research.meaning_permute.score "$RUCOLA" "$WORK/transfer_pairs.json" "$WORK/transfer_rucola.json"
python -m research.meaning_permute.fluency "$WORK/transfer_pairs.json" "$WORK/transfer_t5.json" "$CT2" --tokenizer "$SPIECE"
python -m research.meaning_permute.rank "$TINY2" "$RANK" "$WORK/transfer_pairs.json" "$WORK/transfer_s93.json"
~~~

## Разметка и отчёты

Для новой независимой проверки создать файл пар со скрытыми оценками, затем передать `--grades` с одной восьмеричной цифрой на пару. Цифра суммирует 4 за отсутствие замечаний по смыслу, 2 за грамматику и 1 за естественность. Для второй очереди всех остальных пар оба раза добавить `--remainder`. При использовании готовой разметки пропустить этот шаг.

~~~bash
python -m research.meaning_permute.review "$WORK/transfer_pairs.json" "$WORK/blind.json"
python -m research.meaning_permute.review "$WORK/transfer_pairs.json" "$WORK/new_grades.json" --grades "$WORK/labels.txt"
~~~

Ниже используются сохранённые рейтинги и оценки пар. Для проверки новых расчётов укажите пути к пересчитанным файлам вместо сохранённых.

~~~bash
python -m research.meaning_permute.stats "$WORK/first_pairs.json" "$R/first.json" "$R/first_grades.json" "$R/first_rucola.json" "$WORK/first_review.json" --t5 "$R/first_t5.json" --qwen "$R/first_qwen.json"
python -m research.meaning_permute.stats "$WORK/transfer_pairs.json" "$R/transfer.json" "$R/transfer_grades.json" "$R/transfer_rucola.json" "$WORK/transfer_review.json" --t5 "$R/transfer_t5.json" --rank "$R/transfer_s93.json"
python -m research.meaning_permute.stats "$WORK/transfer_pairs.json" "$R/transfer.json" "$R/transfer_grades.json" "$R/transfer_rucola.json" "$WORK/full_review.json" --t5 "$R/transfer_t5.json" --rank "$R/transfer_s93.json" --remainder "$R/remainder_grades.json"
~~~
