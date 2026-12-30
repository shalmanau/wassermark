# Повторение S84–S85

Запуск из корня проекта в Python 3.12. Нужны зависимости `pip install -e '.[test,live,research]'`. Значение `WORK` указывает на отдельный рабочий каталог. Модель предложений MiniLM в INT8 задана контрольными суммами в [minilm.py](../../src/wassermark/minilm.py). Переводчики Helsinki-NLP OPUS-MT лежат в каталогах `ru-en` и `en-ru` в `MODELS`, см. [загрузку](../RUNBOOK.md) и [конфигурацию Fast](../live/README.md). Локальный T5 требует около 2 ГБ на диске. Для повторения поиска на пересказах достаточно MiniLM и корпуса.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WORK="$PWD/../scratch/s84" MODELS="$PWD/../scratch/models" ENC="$PWD/../scratch/test_onnx"
mkdir -p "$WORK"
wassermark fetch-model --model "$ENC"
python -m research.abstract_s84.corpus "$WORK/corpus.json"
python -m research.abstract_s84.trial "$WORK" "$ENC" --quick
python -m research.abstract_s84.replicate "$WORK" "$ENC" --snapshot "$WORK/wikinews.jsonl"
cp research/abstract_s84/evidence/{retold,reworded,recast}.json "$WORK/"
python -m research.abstract_s84.retrieval "$WORK" "$ENC"
python -m research.abstract_s84.replicate "$WORK" "$ENC"
python -m research.abstract_s84.dense_retell "$WORK" "$ENC"
python -m research.abstract_s84.long "$WORK/wikinews.jsonl" "$ENC"
```

Команды с `--snapshot` и без него подготавливают новую выборку и затем оценивают независимые пересказы. Для первичной серии использованы три значения seed, 2027, 2039 и 2053. Рецензирование и свободный пересказ только для первого. Номера статей взяты из снимка по порядку строк. Повторная выборка использует другие статьи и seed 8402. После каждой трансформации границы предложений определяются заново. Исходная статья известна читателю кроме явно обозначенного слепого режима. Слепому читателю задаются ширина и seed. В демонстрации seed фиксирован на 2039.

[Входы и оценки](evidence/) содержат производные материалы, в том числе пересказы ИИ по статьям участников Викиновостей, CC BY 2.5 согласно [описанию корпуса и ссылкам на историю статей](CORPUS.md). Для 16 дополнительных статей URL и идентификаторы указаны в [replication.json](evidence/replication.json). Эти сокращения и пересказы созданы в экспериментальных целях, содержат пропуски и возможные ошибки. Это не проверенные новостные сообщения. Воспроизведение измерений на готовых текстах не требует повторять сам генеративный этап с ИИ-ассистентом.

## Перевод и перефразирование

```bash
python -m research.abstract_s84.restore "$WORK"
python -m research.abstract_s84.trial "$WORK" "$ENC"
python -m research.abstract_s84.rate "$WORK" "$ENC"
python -m research.abstract_s84.blind_quality "$WORK" "$ENC"
python -m research.abstract_s84.dense_trial "$WORK" --encoder "$ENC" --report
python -m research.abstract_s84.stats
WM_OPUS_MODELS="$MODELS" python -m pytest -q tests/test_abstract* tests/test_live_tools.py tests/test_live_translate.py
```

`transform` пропускает готовые файлы кэша. Если работы выполнены на другой машине, перенесите в WORK пары en/ru для mt и rephrase. Для пересчёта с нуля используйте пустой каталог. Сравните с [архивом](evidence/) по номерам и предсказаниям без полей времени. Для S85 и 64 бит скрипты сохраняют файлы прямо в каталог опыта. Статистика по S84 читается из архива, для своего прогона замените соответствующие файлы его копии. Числа могут отличаться при смене среды исполнения нейросетей, особенно при равных оценках.

Архив содержит только результаты преобразований со ссылками по SHA-256 исходных строк, без копии корпуса. В `restore` файлы кэша в WORK заменяются архивными. Для генерации преобразований с нуля вместо `restore` в отдельном каталоге с корпусом выполните следующие команды. В этой серии T5 на CPU использовал динамический INT8 и жадный выбор. Планируемая версия с тремя лучами отражена отдельно в `gpu.py`. Первая загрузка ruT5 в Kaggle завершилась HTTP 502, при повторной загрузке долго не было весов. Для CPU установлены три потока на русском и один на английском. Возможны отличия при смене процессора.

```bash
python -m research.rewriting.weights "$MODELS"
for lang in ru en; do
  python -m research.abstract_s84.fallback "$WORK" "$MODELS" "$lang"
  cp "$WORK/$lang-cpu.json" "$WORK/$lang-rephrase.json"
done
python -m research.abstract_s84.transform "$WORK" "$MODELS"
```

Приватный вариант с тремя лучами только для T5, для отдельной проверки чувствительности к преобразованию. Нужна активная авторизация Kaggle. Программа сборки получает код и открытые новости, ключи в пакет не входят. Содержимое kernel-metadata.json проверить до отправки. Лимит 900 секунд. Скачивать вывод после завершения.

```bash
python -m research.abstract_s84.pack "$KAGGLE_USERNAME" "$WORK" "$WORK/notebook"
kaggle kernels push -p "$WORK/notebook" -t 900 --accelerator NvidiaTeslaT4
kaggle kernels status "$KAGGLE_USERNAME/wassermark-summary-s84"
kaggle kernels output "$KAGGLE_USERNAME/wassermark-summary-s84" -p "$WORK/gpu"
cp "$WORK"/gpu/{ru,en}-rephrase.json "$WORK/"
```

## Проверка архива

В [hashes.json](hashes.json) приведены SHA-256 исходных пересказов, машинных результатов и оценок в каталоге evidence, вычисленные при архивации. Это защита от случайного изменения после эксперимента. Команда `python -m research.abstract_s84.verify` проверяет связи между опытом, оценками и пересказами без загрузки моделей. Для повторения S86 см. [отдельные команды](SHORTDROP.md). Проверка длины при записи через веб-интерфейс использует тот же код, что и исследование. Все выбранные фразы уже присутствуют в исходной статье. В S85 и S86 короткий перечень указательных местоимений и связок на двух языках повышает штраф за риск обрыва контекста. Само число не хранится в этих словах, замен нет.

## Состояние вычислений

Две попытки в приватном Kaggle. В первой получен HTTP 502 при скачивании русской модели. Во второй был включён повторный запрос частями. Последняя запись журнала — повторная загрузка, после лимита 900 секунд статус `CANCEL_ACKNOWLEDGED`. Из выходных файлов получены только журнал и манифест. Прогнозов GPU для T5 нет. Осталось около 9 ч 59 мин GPU, зарезервировано работающими сессиями 0. Повторять сетевую попытку без предварительного кэширования весов нецелесообразно. Полный эксперимент на CPU воспроизведён из сохранённых преобразований. Все 73 теста из команды выше прошли.
