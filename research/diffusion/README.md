# H2 · Лексическая метка для генераторов с разным порядком выбора токенов

**Пока установлена переносимость балла на параллельных фразах.** Для вывода о распознавании текста с внедрённой меткой нужны отдельные опыты H2b и H2c. Высокое согласие на исходных переводах само по себе не доказывает устойчивость к перефразированию или приемлемый FPR.

[Идея, аналоги и условия H2a](protocol.md) · [Протокол H2b](pilot.md) · [Перенос на Qwen](qwen_transfer.md) · [Проверка перефразирования](paraphrase.md) · [Протокол H2c](qwen_pilot.md) · [Самопроверка ограничений](critique.md)

## Дешёвые проверки

Используем три ключа 17, 43 и 101. Числа в таблице — средние корреляции Пирсона баллов на двух сторонах одной пары фраз. Единица анализа здесь — пара, идентификаторы документов в OPUS-100 недоступны. Подробные результаты и интервалы приведены в соответствующих JSON.

| Без внедрения метки | n | Unigram | Случайные лексические знаки | Односторонняя регрессия | H2 | Переставленные немецкие баллы H2 |
|---|---:|---:|---:|---:|---:|---:|
| [OPUS-100](opus.json) | 6 587 | 0,265 | 0,105 | 0,494 | 0,769 | 0,004 |
| [WMT16](wmt16.json) | 2 056 | 0,121 | 0,024 | 0,445 | 0,706 | 0,002 |

[Перенос H2 на Qwen](qwen_transfer.json) дал 0,757 на OPUS-100 и 0,707 на WMT16 при сопоставлении латинских BPE по написанию. Повторное обучение таблиц на Qwen дало 0,738 и 0,659 соответственно. Обычные BPE всех четырёх проверенных токенизаторов совпали по строковым типам и на 17 286 текстах. Спецтокены различаются. Для пилота фиксируем перенос исходных таблиц по написанию.

[ASSET и PAWS-X](paraphrase.json) выявили ограничение. На 3 200 английских упрощениях 320 исходников корреляция H2 была 0,813 против 0,782 для случайной лексической таблицы. После вычитания общих признаков в 2 722 пригодных парах осталось 0,037 против 0,040. Разница −0,002 при парном интервале от −0,045 до 0,037. Заявленный критерий не выполнен. На PAWS-X корреляция у 730 пар с разным смыслом 0,945, у 598 перефразирований 0,942. По такому баллу нельзя судить о неизменности смысла.

## Воспроизведение

Все команды выполняются из корня репозитория в отдельной среде Python 3.12. Локальная среда проверки использовала PyTorch 2.8.0 CPU, Transformers 4.57.6, NumPy 2.3.5, SciPy 1.17.0, PyArrow 27.0.0. Для последующих запусков стоит записывать точные версии и оборудование. Каталог работы находится вне репозитория. Переводы и тексты не следует включать в публичные результаты.

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 numpy==2.3.5 scipy==1.17.0 pyarrow==27.0.0 sentencepiece==0.2.3 sacremoses==0.1.1 safetensors==0.8.0 requests pytest
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export H2_DIR="$PWD/../h2-private"
mkdir -p "$H2_DIR"
python -m pytest -q tests/test_diffusion.py tests/test_qwen3.py
```

[Скрипт подготовки](qwen_marks.py) фиксирует адреса и контрольные суммы минимальных данных OPUS-100, WMT16 и GPT-2 BPE. Для H2a не нужны веса генераторов.

```bash
python - <<'PY'
from pathlib import Path
import os
from research.diffusion.qwen_marks import DATA
from research.diffusion.qwen_pilot import fetch
for name, (url, digest) in DATA.items():
    fetch(Path(os.environ["H2_DIR"]) / name, url, digest)
PY
python -m research.diffusion.align --opus "$H2_DIR/opus100-de-en.parquet" \
  --wmt "$H2_DIR/validation.jsonl" --tokenizer "$H2_DIR/gpt2-tokenizer.json" \
  --tables "$H2_DIR/tables.npz" --results "$H2_DIR/opus.json"
python -m research.diffusion.align --external --wmt "$H2_DIR/validation.jsonl" \
  --tokenizer "$H2_DIR/gpt2-tokenizer.json" --tables "$H2_DIR/tables.npz" \
  --results "$H2_DIR/wmt16.json"
```

На эталонной среде исходная таблица имеет SHA-256 `1ff9c4bb8860afa1dff42809598111afd46209945f601a20bfef0d3663ea83e9`. При замене численной библиотеки сравнивать также сами векторы и оценки. Для [ASSET validation](https://huggingface.co/datasets/facebook/asset/tree/c7f2fa4bae55ae656091805d4416c1374582bb4e/simplification) и [PAWS-X EN validation](https://huggingface.co/datasets/google-research-datasets/paws-x/tree/4cd8187c404bda33cb1f62b49b001115862acf37/en) скрипт сам проверяет SHA-256. Для проверки переноса укажите каталог с четырьмя папками имён моделей из `qwen_transfer.MODELS`, в каждой нужен только tokenizer.json.

```bash
python -m research.diffusion.paraphrase --asset "$H2_DIR/asset-validation.parquet" \
  --paws "$H2_DIR/paws-validation.parquet" --tables "$H2_DIR/tables.npz" \
  --tokenizer "$H2_DIR/gpt2-tokenizer.json" --out "$H2_DIR/paraphrase.json"
python -m research.diffusion.qwen_transfer --qwen "$H2_DIR/qwen" \
  --opus "$H2_DIR/opus100-de-en.parquet" --wmt "$H2_DIR/validation.jsonl" \
  --frozen "$H2_DIR/tables.npz" --tables "$H2_DIR/qwen-tables.npz" --out "$H2_DIR/qwen-transfer.json"
```

## H2b на MDLM-OWT

[Декодер](../../src/wassermark/diffusion.py) считывает только safetensors и использует встроенные операции PyTorch. Независимый код из репозитория модели не исполняется при генерации. Настройки и ограничения модели приведены в [протоколе](pilot.md). Для полноценного опыта нужны 6 048 продолжений и дополнительно 672 для прогрева и настройки. На одном CPU это многочасовая работа. Прежде чем начинать полный опыт, полезно проверить интеграцию на `--smoke`. Это 14 ответов по 4 токена исключительно на настроечных запросах, итоговую точность по нему не оцениваем.

```bash
python -m research.diffusion.pilot --models "$H2_DIR/models" --cache "$H2_DIR" \
  --out "$H2_DIR/smoke" --tables "$H2_DIR/tables.npz" --batch 2 --smoke --checkpoint
python -m research.diffusion.pilot --models "$H2_DIR/models" --cache "$H2_DIR" \
  --out "$H2_DIR/h2b" --tables "$H2_DIR/tables.npz" --batch 48 --model mdlm --checkpoint
python -m research.diffusion.report "$H2_DIR/h2b" "$H2_DIR/gpt2-tokenizer.json" \
  --tables "$H2_DIR/tables.npz"
```

Флаг `--checkpoint` разрешает повтор запуска с тем же каталогом и аргументами. Отдельно сохраняются генерации, чистые состояния для δ, внешняя NLL и перевод по батчам. Проверяются входы, код и версии пакетов. При перезапуске времена сохранённых батчей берутся из исходных вычислений. Общее время процесса относится только к последней попытке. Параллельная запись в один каталог не поддерживается. В локальной проверке с 24 восстановленными и тремя пересчитанными батчами все три итоговых файла совпали побайтно с исходным запуском. Это проверка восстановления, не точности самой маркировки.

[Конфигурация закрытого ноутбука](pilot.json) использует GPU и обучает таблицы по исходным данным внутри запуска. CPU и CUDA могут дать разные выборки при одинаковых seed. Публиковать только сводные показатели. Файл `progress.json` содержит раздельные затраты, `report.json` содержит оценки по ключам и сводку. Итоговый разбор должен учитывать стоимость и качество одновременно.

## H2d по чистым траекториям MDLM

[План, вывод и результаты](response.md) используют только чистую настроечную партию из 48 запросов. Приватный каталог H2b должен содержать файлы `checkpoints/inputs.json`, `checkpoints/draw/trace-00000.npz` и `sources.json`. Для новой репликации нужен собственный файл калибровки, поскольку в хеш NPZ входят и времена вычисления. Переводы сохраняются локально. Публичный [прогноз](forecast.json) не содержит продолжений. Его значения и проверяемые условия после выполнения H2b не меняются.

```bash
python -m research.diffusion.replay_trace --run "$H2_DIR/h2b" --tables "$H2_DIR/tables.npz" \
  --tokenizer "$H2_DIR/gpt2-tokenizer.json" --out "$H2_DIR/calibration.json"
python -m research.diffusion.response_translate --run "$H2_DIR/h2b" --model "$H2_DIR/models/en-de" \
  --tokenizer "$H2_DIR/gpt2-tokenizer.json" --calibration "$H2_DIR/calibration.json" \
  --out "$H2_DIR/h2d-private.json"
python -m research.diffusion.response --run "$H2_DIR/h2b" --tables "$H2_DIR/tables.npz" \
  --tokenizer "$H2_DIR/gpt2-tokenizer.json" --calibration "$H2_DIR/calibration.json" \
  --translations "$H2_DIR/h2d-private.json" --out "$H2_DIR/forecast.json"
python -m research.diffusion.response_compare "$H2_DIR/forecast.json" \
  "$H2_DIR/h2b/report.json" "$H2_DIR/comparison.json"
```

Для внешнего сопоставления с замороженным прогнозом в последней команде использовать `research/diffusion/forecast.json` как первый аргумент. Необходим полный `report.json` с 288 парными запросами. Если бюджет KL не соблюдён, проверка будет помечена неоднозначной.

## Qwen3 и A2D MDLM

[Сопоставление моделей](qwen3_check.md) и [результаты проверки](qwen3_check.json) относятся к контролю кода на двух вручную составленных запросах. Для четырёх масок на CPU fp32 проверены все 151 936 логитов на позицию, максимальное абсолютное отличие от проверенного исходного forward равно нулю. Адреса и контрольные суммы моделей перечислены в [адаптере](../../src/wassermark/qwen3.py). Диффузионная модель имеет собственные веса и двустороннее внимание.

[Проверка на 24 открытых вопросах](qwen_engineering.md) выявила низкое качество ответов MDLM при формально успешной проверке длины и повторов. По [слепому чтению](../qwen/AUDIT.md) 13/24 ответов AR и 6/24 MDLM получили хотя бы один балл из двух. **Открытая версия H2c остановлена до пилота из 384 вопросов.** В следующем инженерном опыте [H2c-2](qwen_fact.md) с явно заданным фактом на других 24 вопросах порог преодолели 19/24 у AR и 24/24 у MDLM. Более 94% слов в среднем уже имелись в вопросе и подсказке для каждой модели. Примеры не содержат водяного знака. Для повторения обоих инженерных опытов нужны только `tune.jsonl` из [Q1](../qwen/PROTOCOL.md) и две модели. Ветка clean не загружает OPUS или таблицы.

```bash
python -m research.qwen.prepare "$H2_DIR/sciq-raw" "$H2_DIR/sciq"
python -m research.diffusion.qwen_pilot --engineering --family both --arms clean \
  --device cpu --models "$H2_DIR/qwen" --tune "$H2_DIR/sciq/tune.jsonl" \
  --out "$H2_DIR/q-check"
python -m research.diffusion.qwen_fact "$H2_DIR/sciq/tune.jsonl" "$H2_DIR/qwen" "$H2_DIR/q-fact"
python -m research.qwen.blind "$H2_DIR/q-fact"
```

[Пакет H2c-2](qwen_fact.json) собирается через `scripts/pack_kernel.py` с параметрами `--cpu --data tune.jsonl путь`. Изначальная проверка [Q1](../qwen/check.py) сохранила строки без токенов. Для повторения оценки этих файлов служит [скрипт аудита BPE](qwen_engineering.py). Новый раннер в H2c-2 сохраняет и токены.

[Исходный план пяти ветвей](qwen_pilot.md), [пакет полной генерации](qwen_marked.json) и [оценка](qwen_report.py) сохранены для разбора методики. Важно, что критерий перехода к такому запуску на открытых вопросах не выполнен. Для полного контроля DMark понадобилось бы около 2,68 ГиБ под упакованную таблицу на CPU и столько же на GPU. Результаты контрольной генерации и обезличивания ответов остаются приватными. Автоматическое прохождение проверки само по себе не подтверждает фактическую точность ответов.
