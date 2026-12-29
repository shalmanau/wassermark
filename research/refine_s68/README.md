# S68. Уточнение частых соседств

Для двух соседних слов a и b исходная метка H использует a и первую часть b из словаря Qwen. Частые сочетания встречаются сразу в тысячах текстов. При одном и том же ключе решение о таком сочетании влияет сразу на все эти тексты. В варианте split только для частых сочетаний мы также учитываем слово перед a. Так реже совпадают вклады у разных ответов. Цена для текста после редактирования — иногда меняется ещё один вклад.

- [Предварительные гипотезы и сравнения](PLAN.md) и [теория](THEORY.md). Оценки дисперсии относятся к доле обнаружений на всём фиксированном наборе при изменении ключа.
- [Расчёт на текстах, архивных траекториях и прежних трёх ключах](RESULTS.md).
- [План сравнения панелей](PUBLIC_PLAN.md) и [результаты](PANEL.md) на двух наборах по 128 ключей. В [reference.csv](reference.csv) число чтений по каждому из 128 прежних ключей. Статистика в [reference.json](reference.json).
- [Живой адаптер для отдельного опыта](ADAPTER.md). Ни эти подсчёты, ни сохранённые траектории не заменяют проверки качества новых генераций.

## Воспроизведение

Из корня репозитория в окружении проекта. Укажите файл `WM_TOKENIZER` из [манифеста словарей](tokenizers.json), два каталога `RU_CONTROLS` и `EN_CONTROLS` с [прежними немаркированными выборками](../pivot_overlap/README.md), каталог `S66` с [проверкой переноса](../transfer_s66/RESULTS.md). Для подготовки последнего подходит `python -m research.transfer_s66.fetch "$S66"`. Траектории [S49](../trace_s49/evidence/) включены в репозиторий.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
base=$(mktemp -d)
python - "$base" <<'PY'
from pathlib import Path
import json, sys
from research.refine_s68.adapter import load_common
for lang in ["ru","en"]:
    raw = json.dumps(sorted(load_common(lang)), ensure_ascii=False)
    (Path(sys.argv[1])/(lang+"_list.json")).write_text(raw, encoding="utf-8")
PY
python -m pytest -q research/refine_s68
for lang in ru en
do
    controls="$RU_CONTROLS"
    if test "$lang" = en; then controls="$EN_CONTROLS"; fi
    python -m research.refine_s68.graphs "$S66" "$controls" "$base" "$lang" "$WM_TOKENIZER" "$base/graphs.json"
    python -m research.refine_s68.public "$S66" "$controls" "$base" "$lang" "$WM_TOKENIZER" "$base/keys_$lang.json" --native
done
python -m research.refine_s68.replay "$base" "$WM_TOKENIZER" "$base/replay.json"
python -m research.refine_s68.analysis "$base"
python -m research.refine_s68.panel "$base" thresholds --dest "$base"
python -m research.refine_s68.replay "$base" "$WM_TOKENIZER" "$base/adjusted.json" --thresholds "$base/levels.json"
python -m research.refine_s68.panel "$base" keys
for panel in reference fresh
do
    for lang in ru en
    do
        controls="$RU_CONTROLS"
        if test "$lang" = en; then controls="$EN_CONTROLS"; fi
        python -m research.refine_s68.public "$S66" "$controls" "$base" "$lang" "$WM_TOKENIZER" "$base/${panel}_$lang.json" --native --panel "$panel"
    done
    python -m research.refine_s68.panel "$base" "$panel"
done
```

Вспомогательные файлы, включая контрольные точки по корпусу, находятся в `$base`. Программы `analysis` и `panel` без флага `--dest` сохраняют итог рядом с собственными исходниками. Для размещения в отдельном существующем каталоге добавьте этот флаг с путём. Для продолжения прерванного замера используйте тот же каталог и ту же версию кода. Списки из [common.json](common.json) при развёртывании сверяются с SHA-256 исходных отборов S53. Контрольные тексты для настройки порога, обучения списка и проверки разделены как в S53.

Для `--native` необходимы Linux, `cc` и системная libsodium. В [library.c](library.c) используется штатная библиотечная реализация BLAKE2b с теми же параметрами S50 для пакетного подсчёта. Можно убрать флаг и использовать путь Python, вычисляющий те же ячейки. Каждый запуск сверяет их со скалярной реализацией. Для нового режима split это отдельная проверка от сверки старых результатов H и маски на совпадающих панелях. Измеренное процессорное время и максимум памяти зависят от машины.
