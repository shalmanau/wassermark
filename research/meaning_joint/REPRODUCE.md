# Повторение S89

[Корпус и атрибуция](../abstract_s84/CORPUS.md) · [Подготовка входа S84](../abstract_s84/REPRODUCE.md) · [Пилот M87](../meaning_prior/RESULTS.md) · [Алгоритм](METHOD.md)

Зависимости проекта с наборами test, live и research. Запуск из корня проекта в Python 3.12. Все измерения используют один поток CPU. Для проверки алгоритма и сводок по сохранённым отчётам не нужны модели или загрузка новостей.

~~~bash
source /workspace/scratch/setup.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
J=research/meaning_joint
python -B -m pytest -q -p no:cacheprovider "$J/test_codec.py"
python -B -m research.meaning_joint.stats "$J/joint.json"
python -B -m research.meaning_joint.stats "$J/joint.json" --lang ru --csv
python -B -m research.meaning_joint.stats "$J/joint.json" --lang en --csv
python -B -m research.meaning_joint.stats "$J/editor_run.json" --csv
~~~

Пути соответствуют локальному стенду. Для чистого прогона укажите другой пустой каталог W. Снимок Викиновостей проверяется по SHA-256 S84. Передача корпуса читателю нигде не требуется. Готовые модели — OPUS-MT Helsinki-NLP ru-en, en-ru и [en-de](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/tree/6183067f769a302e3861815543b9f312c71b0ca4), T5 из S84 и [MiniLM INT8](../../src/wassermark/minilm.py). При повторном запуске используйте модели и конфигурации из соответствующих опытов. Переиспользуются точные совпадения строк из кэшей S84 и M87. Для пересказов это существенно, поскольку динамическая квантизация зависит от состава партии.

~~~bash
W=/workspace/scratch/m87/refs
C=/workspace/scratch/s84/corpus.json
M=/workspace/scratch/models
S=/workspace/scratch/semantic/s75/wikinews.jsonl
E=/workspace/scratch/test_onnx

python -B -m research.meaning_prior.prepare "$C" "$M" "$W/pilot"
python -B -m research.meaning_joint.prepare "$C" "$M" "$W/pilot" "$W/joint"
python -B -m research.meaning_joint.german "$M/en-de" "$W/joint"
python -B -m research.meaning_joint.run "$C" "$W/joint" "$W/joint.json" --encoder "$E"
python -B -m research.meaning_joint.stats "$W/joint.json"
python -B -m research.meaning_joint.null "$C" "$S" "$W/null.json"

python -B -m research.meaning_joint.editor "$C"
python -B -m research.meaning_joint.editor_prepare "$C" "$M" "$W/joint" "$W/editor"
python -B -m research.meaning_joint.run "$C" "$W/joint" "$W/editor_run.json" --editor "$W/editor"
python -B -m research.meaning_joint.stats "$W/editor_run.json"
python -B -m research.meaning_joint.rerun "$C" "$W/joint" "$W/editor" \
  "$W/editor_run.json" "$M/ru-en" "$W/editor/samples.json" "$W/rerun.json"
~~~

Входные преобразования (включая варианты, которые затем отсеются) делаются заранее. Преобразования, включённые в систему при записи, задаёт словарь METHODS в run.py. Остальные применяются при проверке. Для каждой позиции сохраняется версия по исходному предложению и номеру замены. При проверке заново определяются границы в видимой выходной строке. Каждую переведённую или перефразированную статью читаем ещё раз с нуля. В отчёте rerun заново вызывается RU→EN с разбиением и формированием партий только по выбранному документу.

## Схема данных

* В ratings.json номера 1…15. В facts перечислены допустимые по смыслу правки, в language — допустимые по языку, в reasons — одна заметка по каждой позиции. В editor.json находятся операции замены на массиве исходных слов, разделённых пробелами. Координаты задают полуоткрытый интервал с нуля в исходной строке. Операции применяются с конца.
* В joint.json и editor_run.json у каждого документа есть варианты отбора pools. Каждый элемент records соответствует одному ключу, ширине проверки и способу. Массив masks индексируется номером 0…15. Значение −1 означает отказ отправителя, в остальных случаях выбор i-й позиции задают два бита начиная с 2i, i считается с нуля. Версия 0 всегда исходная.
* В строках trace индекс тоже соответствует сообщению. Шестнадцатеричная цифра — реальный результат чтения, точка — отказ читателя, восклицательный знак — изменившееся при повторном разборе разбиение, дефис — отправитель не нашёл решения. В quality плюс означает, что каждая замена проходит открытую оценку по двум осям. Для S89-E допустимость вариантов условно принята до проверки выбранных выходов. Неприемлемая правка отмечена буквой x. В качестве доказательства качества для всего документа эта строка не используется.
* В таблицах sent — число отправленных статей, clean — точное чтение в исходном языке. Остальные отдельные каналы считаются независимо от точности на MT. Поля pair_beam, pair_back, pair_para и pair_de дополнительно требуют успеха на исходнике и основном MT. В edits, distance, rank и nullity выводятся суммы, их знаменатели — отправленные статьи для первых двух и число пар «статья, ключ» для последних. Для четырёх вариантов nullity относится к линейному ослаблению. Результаты экспериментов хранят время и контрольные суммы выходов моделей. Время и версии могут различаться между машинами.

Для дополнительных проверок используют те же значения W, C, S и J. В файле retold.json — свободные пересказы ассистента, созданные по заранее выбранным редакциям текстов [участников Викиновостей](../abstract_s84/CORPUS.md), CC BY 2.5. Это материалы эксперимента. Они могут содержать неточности. Проверяется хеш отправленной статьи, чтобы исключить подмену основы пересказа.

~~~bash
python -B -m research.meaning_joint.audit
python -B -m research.meaning_joint.drift "$C" "$W/joint" "$W/joint.json"
python -B -m research.meaning_joint.drift "$C" "$W/joint" "$W/editor_run.json" --editor "$W/editor"
python -B -m research.meaning_joint.retell "$C" --rerun "$W/rerun.json" --report "$W/editor_run.json"
python -B -m research.meaning_joint.byte_probe "$C" "$W/joint" "$W/editor" "$S" "$W/byte.json"
python -B -m research.meaning_joint.byte_stats
~~~

Статическая сверка audit и byte_stats по умолчанию использует отчёты в исследовательской папке. В опыте с байтом каждые два знака соответствуют одному сообщению. Дефисы обозначают отказ автора, точки — отказ читателя. HEX 00…ff — прочитанный байт. Массив counts совместного способа хранит число различных подходящих комбинаций для каждого значения.
