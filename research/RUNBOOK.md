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
