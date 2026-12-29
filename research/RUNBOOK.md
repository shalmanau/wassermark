# Воспроизведение и продолжение

Сначала сверить [журнал](LOG.md), планы опытов и опубликованные версии. Не связывать единицы наблюдения из разных испытаний. Идентификаторы исходных фраз разделяют данные до оценивания. Генератор случайных чисел и контрольные суммы записываются с каждым независимым набором.

## Локальный запуск

Из корня репозитория создать чистый каталог вне Git. Установка нужных зависимостей приведена [в README](../README.md). На машине без GPU лучше брать CPU-сборку PyTorch. Воспроизводимая конфигурация основных локальных проверок — Python 3.12.14, NumPy 2.3.5, SciPy 1.17, PyTorch 2.8.0+cpu, Transformers 4.57.6, ONNX Runtime 1.32, tokenizers 0.22.2. Точные версии в агрегатах имеют приоритет. Отдельно см. [проверку Q1](qwen/results/check_stats.json) в среде Kaggle.

```bash
export ROOT="$PWD/../wm-run"
mkdir -p "$ROOT"
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
wassermark fetch-model --model "$ROOT/minilm"
python -m research.qwen.prepare "$ROOT/data/sciq" "$ROOT/sciq"
```

### H5c

```bash
python -m research.assignment.prepare "$ROOT/data" "$ROOT/heldout" --replay-ids
python -m research.assignment.prepare "$ROOT/data" "$ROOT/heldout" --model "$ROOT/minilm"
python -m research.assignment.heldout "$ROOT/heldout" "$ROOT/scores" --out "$ROOT/results"
```

Сначала проверяются зафиксированные идентификаторы, хеши фраз и состав выборки. Tatoeba публикует обновляемые выгрузки. При исчезновении нужных строк потребуется снимок на дату [протокола](assignment/HELDOUT.md). На точном снимке можно повторить сам отбор с `--select` и отдельным `--ids` в пустой папке. Оригинальные выгрузки не входят в репозиторий. Повторный запуск векторизации использует готовые блоки. Каждый список содержит целое число пар. Перемешивание после отбора компонент определяется [планом](assignment/design.py) и проверяется [хешами](assignment/partitions.json). Первичная точка рассчитывается только при полном файле RU с n=12 и seed 2027. Колонки CSV `cal` означают независимую эмпирическую калибровку, `insufficient` — нехватку калибровочных рядов, `gaussian` и `gaussian_mc` — закон случайного ключа, `uniform_order` — требование случайного порядка, `markov` — консервативную оценку по e-значению.

Для C1 подготовка запросов и бюджет описаны в [протоколе](CARDS.md). H1 и H5a используют [кэш Multi30K](semantic/README.md). Пример численных проверок без исходных текстов новых корпусов

```bash
python -m pytest -q tests/test_assignment.py tests/test_smooth.py tests/test_batch.py tests/test_cards.py
python -m research.smooth.transfer --help
```

## Приватные запуски Kaggle

Работать только с аккаунтом, на который получено разрешение. Использовать официальный Kaggle CLI с настроенной **вне проекта** авторизацией. Не помещать токен в ноутбук, командную строку, логи или Git. Проверять бесплатную квоту и текущие работы перед запуском. Папка сборки предназначена лишь для двух создаваемых файлов. В примере пользовательское имя задано переменной `KAGGLE_USER`, это публичный идентификатор аккаунта. Подменить уникальный slug при самостоятельном повторе. Скрипт упаковки принимает явный список исходных файлов и не содержит авторизации.

```bash
kaggle quota
python scripts/pack_kernel.py "$ROOT/kernel" "$KAGGLE_USER" wassermark-qwen-check research/qwen/check.json --cpu --data tune.jsonl "$ROOT/sciq/tune.jsonl"
kaggle kernels push -p "$ROOT/kernel" -t 1800
kaggle kernels status "$KAGGLE_USER/wassermark-qwen-check"
kaggle kernels output "$KAGGLE_USER/wassermark-qwen-check" -p "$ROOT/result"
```

Другие профили сборки

| Задание | Конфигурация | Дополнительные файлы | Ресурс |
|---|---|---|---|
| C1 | [experiments/cards.json](../experiments/cards.json) | `--data prompts.jsonl <путь к фиксированному JSONL>` | T4 |
| H2b | [diffusion/pilot.json](diffusion/pilot.json) | — | T4 |
| Q1 | [qwen/check.json](qwen/check.json) | `--data tune.jsonl <путь>` | `--cpu` |
| Q2 | [qwen/q2.json](qwen/q2.json) | `--data tune.jsonl <путь>` | `--cpu` |
| H2c-2 | [diffusion/qwen_fact.json](diffusion/qwen_fact.json) | `--data tune.jsonl <путь>` | `--cpu` |

Вариант для T4 собирается без `--cpu`, при отправке через CLI указывается `--accelerator NvidiaTeslaT4` и лимит времени. Не дублировать задание, остающееся в очереди. Сохранить `source_manifest.json` и сверить версию перед переносом результатов. Полученные JSONL с текстами держать вне репозитория. Нулевые наблюдения и ошибки сохранять в отчёте. Хронология в [LOG.md](LOG.md). По уточнённому запросу пользователя работа с GitHub Pages и интерфейсом приостановлена. Продолжаются испытания основной научной программы. Вести журналы в research/, исходники и отчёты отправлять в main.

## Продолжение после R2

Текстовые входы, кэши моделей и ключи держим вне репозитория. Все инструкции рассчитаны на запуск из корня. Для исследований нужна установка `python -m pip install -e '.[research]'`. Тексты демонстрации двух исправленных предложений доступны без загрузки модели.

```bash
python -m research.sentence_payload.cli encode --value 2026 > "$ROOT/sky.txt"
python -m research.sentence_payload.demo 3 11 < "$ROOT/sky.txt" | python -m research.sentence_payload.cli decode
python -m research.payload_wide.cli encode research/payload_wide/example.txt --key 2027 --value 176 --bits 16 > "$ROOT/list.txt"
python -m research.payload_wide.cli decode "$ROOT/list.txt" --key 2027 --alpha 0.001
```

У S9n подготовленный рассказ о небе. Для списка у S4 семантически независимые компоненты. Не смешивайте односегментные нормализованные строки [B6](false_positive/RESULTS.md) и полные ответы [S9n](sentence_payload/NEG_PLAN.md). Параметры, порядок подготовки, публикация только хешей и агрегатов приведены в [S8](syndrome_words/README.md) и [S9n](sentence_payload/README.md).

| Задача | План и подробности |
|---|---|
| Слепая оценка 216 ответов и однословные изменения | [B5q](paired_prose/RESULTS_QUALITY.md) |
| Проверка перефраза и перевода | [R1](rewriting/PLAN.md), [английский](rewriting/EN.md), [русский](rewriting/RU.md), [контроль по 21 мысли](rewriting/EDITORIAL.md) |
| 120 ответов с контролем длины | [R2L](length/RESULTS.md), сборка [пилота](length/pilot.json) |
| Реальное встраивание 8 и 16 бит | [R2S](walsh_clock/R2S.md), [профиль](walsh_clock/r2s.json), [7B](qwen7/RESULTS.md) |
| Проверка наличия без числа и поиск обеих ширин | [S5-L0](joint_payload/README.md) |
| Передача через содержание, без перестановки списка | [S6](semantic_payload/README.md) |
| Сравнение при коротком учебном пояснении и известном факте | [R3](grounded_prose/RESULTS.md), [S11](local_reliability/CONFIRM.md) |
| Проверка порога при отдельной выдаче числа | [S14](layered/SCREEN.md), [прореживание](layered/SPARSE.md), [аналогичные решения](layered/PRIOR.md) |
| Исправление пропущенной, лишней или произвольной фразы | [S9b](sentence_sync/README.md), [масштабирование на ASSET](asset_transfer/README.md) |
| Слова и массивы до 8 байтов, контроль по рангу | [S12](sentence_bytes/README.md), [теория](sentence_bytes/THEORY.md) |
| Упорядочение ответов Qwen двух архитектур | [Q2](assignment/q2/README.md), [Q3](assignment/q3/README.md) |
| Один автономный читатель, метка или 1–8 байтов | [Установка и команды](combined/README.md), [R6](combined6/POSITIVE.md), [R7b](combined7/ROUTED.md) |
| Обычный ответ без перемены сюжета и проверка отправителем | [R4](ordinary_prose/RESULTS.md), [S21](sender_check/DELTA_RESULTS.md) |
| Примеры с расчётами и редактирование | [S16](paired_examples/SCREEN.md), [S16-G](paired_examples/RESULTS.md), [S16-E](rewriter4/RESULTS.md) |
| Выбор вымышленных сущностей | [S17-R](paired_entities/RS_RESULTS.md), [S17-E](paired_entities/EDITS.md), [S17-G](paired_entities/PAIRED.md), [S23](aligned_entities/PLAN.md) |
| Игры на соответствие, перевод и распознавание с листа | [S19](relation_payload/README.md), [границы гарантии](relation_payload/FIXED.md), [S19b](relation_picnic/PLAN.md) |
| Два байта в порядке фраз, пропуски и перевод | [S4](payload_wide/README.md) |

Тестирование всех установленных модулей — `python -m pytest -q`. Учесть, что отдельные эксперименты зависят от сетевых весов и оборудования. Параметры CUDA и контрольные суммы указаны в каталогах. Никогда не загружать локальные ключи в бандл ноутбука. После записи всех ответов зарегистрированных пилотов для анализа сверить идентификаторы источников, точную версию модели и токенизацию. При несовпадении Plain не объединять его как общий контроль.

## S26b, R8 и экспериментальные данные 7B

```bash
pytest -q tests/test_event*.py tests/test_text_cli.py
python -m research.event_insert.verify
python -m research.event_insert.words
python -m research.event_insert.regress "$ROOT/regress.json"
python -m research.event_insert.extra "$ROOT/extra.json"
python -m research.combined8.trial positive "$ROOT/r8-positive.json"
python -m research.combined8.trial null "$ROOT/r8-null.json"
python -m research.combined8.legacy "$HC3" "$WM_TOKENIZER" "$ROOT/r8-legacy.json"
python -m research.independent_editor.evaluate research/independent_editor research/independent_editor/ratings "$ROOT/s23-e.json"
python -m research.translate_events.evaluate "$ROOT/s23-t.json"
python -m research.authoring.evaluate "$WM_TOKENIZER" "$ROOT/s25.json"
```

У S23-E и S23-T есть выходы и оценки. Не принимать выходы слепой подвыборки как человеческую проверку. Для 7B Q7 на двух T4 использовать research/qwen/q7_pilot.json и отдельный вход `--data pilot.jsonl "$ROOT/sciq/pilot.jsonl"`. Веса загружаются с контрольными суммами, хранилище временное. Подробные ограничения и ссылка на [проверку Q7](qwen/Q7.md). Параметр `WM_TOKENIZER` указывает на tokenizer.json модели Qwen3-0.6B. Каталог `HC3` должен содержать проверенные neg.jsonl и neg-full.jsonl.

## S29–S35 и проверка правки одного слова

Примеры с четырьмя реальными городами работают без модели. Исследовательский профиль близких написаний запускается отдельно. Приведённая команда чтения не требует указать вид записи. Режим `certify` предназначен исключительно для P8d без нагрузки, когда соответствующий способ записи был заранее известен.

~~~bash
wassermark-text daylight --demo-key 2039 --lang ru --value 2026 | wassermark-text read --demo-key 2039
python -m research.geo_fuzzy.replay --row 65 --show
export WM_TOKENIZER="$MODELS/Qwen3-0.6B/tokenizer.json"
python -m pytest -q tests/test_word_heads.py tests/test_word_tracks.py tests/test_exercise_reader.py
python -m research.word_calibration.report
~~~

В [S34](word_calibration/RESULTS.md) повтор статистики использует опубликованные массивы p и не требует весов. Для полной пересборки `HC3_SOURCE` — каталог с HC3-ru.parquet и HC3-en.jsonl, `HC3` — с neg-full.jsonl и neg.jsonl, `KERNEL_RESULTS` — корень рабочих каталогов. [Порядок их подготовки](false_positive/PLAN.md). Хеши моделей, температуры и число выходов в соседних run.json, процедуры публичных данных в соответствующих каталогах.

В приватном GPU-ноутбуке [S33-G](word_tracks/gpu.json), [S35](edited_orders/gpu.json), [S30-G](grammar_example/gpu.json) укажите путь к соответствующему gpu_input.jsonl в параметре `--data questions.jsonl`. После загрузки сверить data с SHA-256 входных байтов. В S30-H используется `hy_gpu.json` и `hy_input.jsonl`. При новом прогоне слепой разметки используйте чистую копию каталога, не применяйте старые оценки к другим выходам. В S33-G отложите присоединение сигналов до `python -m research.word_tracks.blind "$BLIND" --freeze`, в S35 аналогично через `research.edited_orders.blind`. Перед этим в первом случае `--make "$TRACKS" "$MODELS"`, во втором `--make "$ORDERS"`. Оригинальные программы прочитывают каждый ответ по идентификатору, поэтому порядок батчей не влияет на отбор. Обсуждение математических отличий и прямые ссылки на источники собраны в [проверке приоритета](review/PRIORITY.md).
