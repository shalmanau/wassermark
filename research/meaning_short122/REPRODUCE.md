# Повтор опыта S122

Запуск из корня проекта в подготовленной среде с моделями S87 и UDPipe. Переменная WORK указывает на новый временный каталог. В нём остаются тексты, варианты и подробная диагностика. В каталоге опыта опубликованы только агрегаты, идентификаторы, хеши, разметка и короткие фрагменты разбора ошибок.

Контрольные суммы исходных наборов проверяет [data.py](data.py). Предыдущий редактор S120 для этого снимка имеет SHA-256 `c6fc34cd2f333b694ffee5f4ddc43055667cf120794ca8e15382c60af561c2db` для meaning_editor.py и `6b6269bdbead06854b0e6875e88932ce7590eb9fb07d6e415c94868e77a36971` для meaning_style.py. Более новые фильтры меняют банк. Перед интерпретацией разметки проверьте хеши кандидатов из [summary.json](summary.json). При изменении порядка или состава предложенных правок прежние метки к ним неприменимы. Изменение состава итоговых текстов требует новой вычитки по хешам.

```bash
source /workspace/scratch/setup.sh
export PYTHONPATH=/workspace/scratch/semantic/s30r/lib:$PYTHONPATH
export WASSERMARK_UDPIPE=/workspace/scratch/semantic/s30r
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORK=$(mktemp -d)
MODELS=/workspace/scratch/m87/runtime
TRAIN=/workspace/scratch/m87/syntax/l116
DEV=/workspace/scratch/m87/dev.json
DATA=/workspace/scratch/s84/corpus.json
REPEAT=/workspace/scratch/s84/check.json
P=research.meaning_short122
python -m "$P.data" --style "$MODELS" "$WORK/style.json" "$DEV" "$DATA"
python -m "$P.pilot" "$WORK/forms.json" "$DEV" "$DATA"
python -m "$P.morph" "$TRAIN" "$WORK/morph.json" "$DEV" "$DATA"
python -m "$P.government" "$TRAIN" "$WORK/government.json" "$DEV" "$DATA"
python -m "$P.mention" "$WORK/mention.json" "$DEV" "$DATA"
python -m "$P.dependency" "$TRAIN" "$MODELS/graph.json" "$WORK/dependency.json" "$DEV" "$DATA"
python -m "$P.oblique" "$WORK/oblique.json" "$DEV" "$DATA"
python -m "$P.mention" "$WORK/repeat.json" "$REPEAT"
python -m "$P.review" --individual "$WORK/forms.json" "$DEV" "$DATA" > "$WORK/forms.txt"
python -m "$P.measure" "$WORK/style.json" "$WORK/full_style.json" "$DEV" "$DATA" \
    --det "$WORK/forms.json" --paradigm "$WORK/morph.json" \
    --government "$WORK/government.json" --mention "$WORK/mention.json" \
    --dependency "$WORK/dependency.json" --oblique "$WORK/oblique.json"
python -m "$P.writing" "$WORK" "$WORK/roundtrip.json" "$DEV" "$DATA"
python -m "$P.package" "$WORK" "$WORK/package.json" "$DEV" "$DATA"
python -m "$P.summary" "$WORK" "$WORK/summary.json" "$REPEAT" "$DEV" "$DATA"
```

Команда review показывает материал для чтения. Для других ветвей меняется имя файла. В случае repeat.json единственный вход — REPEAT. Метки в файлах *grades.json идут в порядке records внутри документа. Файлы roundtrip.json, package.json и summary.json можно сравнивать с опубликованными. В разделе raw_before_repair_exclusion поле gain учитывает вычитку, но ещё включает одну исправленную исходную ошибку. В roundtrip.json её уже нет. Употреблённый в коде термин strong отделяет штатный формат от короткого, без вывода об авторстве текста.

Для дополнительного сравнения ruT5 на тех же вариантах выполняются две стадии. На первой модели нужны только локальные файлы. На второй пересчёт баллов не производится.

```bash
python -m "$P.context" "$WORK" "$MODELS" "$DEV" "$DATA"
python -m "$P.context" "$WORK" "$MODELS" "$DEV" "$DATA" --evaluate "$WORK/context.json"
```
