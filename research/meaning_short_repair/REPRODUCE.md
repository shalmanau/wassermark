# Воспроизведение S104

Из корня проекта, Python 3.12 и окружение основного проекта. Во время
измерений использовался один поток CPU. Все тесты каналов выполняются
без языковой модели, сети и GPU. Для подготовки набора S99 дополнительно
нужны словари pymorphy3. Для повторного получения исходных вариантов
редактора действуют зависимости соответствующих исследований.

## Снимки данных вне Git

Обозначим корень рабочих данных через `$M`. В опыте это
`/workspace/scratch/m87`. Файлы текстов и списки правок не сохраняются
в репозитории. Поле edits описывает замены в исходных символах Python.
Приготовленные наборы проверяются по идентификаторам и хешам
в `tables/*.json`. Каждая пара хешей относится к исходному тексту
и к JSON упорядоченных структур Edit. Дополнительные поля из банка
редактора, например готовые ответы, не читаются алгоритмом.

* `$M/fast/wiki-*.json` и `$M/bank3/wiki-*.json` — снимки S110,
  8 и 14 документов соответственно. Используются только text и edits.
* `$M/channel/subject/primary_p5/edits/*.json` — итоговый строгий
  [S108](../meaning_subject/README.md) для bank2. При повторном запуске
  укажите `$M/channel/subject/primary_p5` как каталог приватной выдачи.
* `$M/../s84/corpus.json`, замороженные [S89-E](../meaning_joint/),
  `$M/syntax/dev2pairs.json` из [S90](../meaning_permute/REPRODUCE.md)
  и `$M/syntax/c96/dev_pairs.json` из
  [S96](../meaning_constructions/REPRODUCE.md). Сохраняются совместимые
  минимальные интервалы изменения слов на очищенных предложениях S89-E.
  Дополнительно S99 применяется ко всему получившемуся исходнику.
  В группе joint добавляются изменения S89-E на четырёх его статьях.
* `$M/channel/mentions/bios.json` из [S99](../meaning_mentions/),
  24 биографических текста. Тренировочные различия S113b для проверки
  чётности — `$M/sparse_data/diff.json`. Из 150 исходных статей 136
  имеют хотя бы одну запись. Узкое словарное сравнение оставляет
  несколько имён даже при требовании двух статей. В основном алгоритме
  нет этого словаря. Правило длины от четырёх выбрано на разработке.
  На срезе из следующих 36 статей после первых 100 правило различает
  196/227 примеров, оптимизированные длины 210/227, словарный вариант
  211/227. Это оценки различимости отдельных наборов, не передачи.

## Команды

```bash
source /workspace/scratch/setup.sh
M=/workspace/scratch/m87
R=research/meaning_short_repair
W="$M/channel/short/reproduction"
mkdir -p "$W/tables"
python -m research.meaning_short_repair.fit "$M/sparse_data/diff.json" "$W/fit.json"
cmp "$R/fit.json" "$W/fit.json"
python -m research.meaning_short_repair.bench "$M" "$W/tables" --families fast s89 bank2 s108 s90 s96s99 joint s99 bank3
diff -r "$R/tables" "$W/tables"
python -m research.meaning_short_repair.verify "$M" "$W/tables" "$W/verification.json"
python -m research.meaning_short_repair.verify "$M" "$W/tables" "$W/long_verification.json" --families bank3_long --schemes q6 long4 reserve
python -m research.meaning_short_repair.compatibility "$M" "$W/tables" "$W/compat.json" --full
python -m research.meaning_short_repair.compatibility "$M" "$W/tables" "$W/holdout.json" --holdout
python -m research.meaning_short_repair.compatibility "$M" "$W/tables" "$W/compat_bank3.json" --family bank3
python -m research.meaning_short_repair.negative "$M" "$W/negative.json"
python -m research.meaning_short_repair.hybrid "$M" "$W/tables" "$W/hybrid.json"
python -m research.meaning_short_repair.bounds "$M" "$W/bounds.csv"
python -m research.meaning_short_repair.small "$M" "$W/small.csv"
python -m pytest -q tests/test_meaning_short_repair.py tests/test_meaning_short_compat.py
```

Команды `python -m research.meaning_short_repair.summary` и
`python -m research.meaning_short_repair.check_hybrid "$M"` пересчитывают
соответственно summary.csv и hybrid_check.json из уже сохранённых таблиц
и индексов. Последняя проверяет каждый **добавочный** успех гибридов
после реальной замены слова и целой группы по всем позициям.
Проверенные интервалы длин для её дополнительного численного контроля
бюджета 1–256, для совместимого алгоритма 1–30 000 и граничные случаи
вплоть до 2³²−1. Формальная граница следует из арифметики бюджетов.

Сравнивать хеши, индексы, результаты чтения, стоимость, число ошибочных
или неоднозначных записей. Время процесса в полях ms, certified_ms,
median_ms и p95_ms зависит от машины. У основного сравнения 69
модульных тестов. Обозначение ключа 0 — SEED, 1 — SEED+b"/test-1",
2 — SEED+b"/test-2". В таблице trial поля с префиксом h_ и hu_
разделяют сообщения. Ранг и достижимость линейной системы до учёта
конфликтов не заменяют итогового успеха. В small.csv число available
точно подсчитано до внешней проверки, success относится только к
фактической записи указанной строки.
