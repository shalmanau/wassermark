# Воспроизведение S97

## Проверка готовых отчётов

Из корня проекта в окружении с установленным пакетом wassermark и его зависимостями. Исходные статьи и веса моделей для этой проверки не нужны. Сверяемся с зафиксированными ответами в соседней папке [S89](../meaning_joint/REPRODUCE.md).

~~~bash
P=research/meaning_pivot
python -B -m pytest -q -p no:cacheprovider "$P/test_pivot.py"
python -B -m research.meaning_pivot.audit
python -B -m research.meaning_pivot.stats "$P/known.json"
python -B -m research.meaning_pivot.stats "$P/known.json" --external "$P/beam.json"
python -B -m research.meaning_pivot.stats "$P/extended.json"
python -B -m research.meaning_pivot.stats "$P/extended.json" --external "$P/extended_beam.json"
~~~

В основной таблице каждая строка охватывает все четыре статьи, три ключа и все номера заранее согласованной ширины. В JSON каждой тройке «статья, ключ, режим» соответствует отдельная запись для каждой ширины, в расширенной серии также для каждой глубины. Номер служит индексом в массиве masks. Два бита с позиции 2i задают вариант русской фразы i с нуля, 0 означает отсутствие правки, −1 вместо маски — отказ автора. В trace каждому номеру отвечают два знака. Два дефиса обозначают отказ автора, два восклицательных знака — отсутствие канонической формы, две точки — отказ последнего этапа чтения. Остальные пары — прочитанный номер в шестнадцатеричной записи, в том числе возможный ошибочный ответ. Показатель triple требует одновременного успеха на русском тексте, T* и U* после T*. Показатель triple_correct во внешних сериях требует ещё и успеха на альтернативном переводе.

Данные old_records импортируются из результатов S89 только для попарного сопоставления. Код audit сверяет каждую маску и результаты чтения, в том числе на прежнем обратном канале aligned. Он отдельно сравнивает совпадающие серии при глубине 4 из двух запусков S97, проверяет полноту и восстанавливает агрегаты из трасс. Там же сверяются таблицы CSV с результатами отдельных передач, времена с журналом по этапам, а контрольные суммы четырёх свободных пересказов с содержанием retold.json.

## Чтение отдельной строки

Общий режим, глубина, ключ и ширина заранее согласованы. Для варианта автора safe читатель выбирает skip. Ввод — одна итоговая статья на русском или английском. Программа read не загружает ни статью-оригинал, ни таблицы вариантов, ни сопоставления фраз. На стандартный вывод поступает десятичное значение либо null. Прогресс перевода направляется в поток ошибок.

~~~bash
source /workspace/scratch/setup.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
C=/workspace/scratch/s84/corpus.json
M=/workspace/scratch/models

python -B -m research.meaning_pivot.sample "$C" ru-3029 \
  | python -B -m research.meaning_pivot.read --models "$M" --mode strict --limit 4 --bits 4 --seed 2027
~~~

Первая команда в конвейере восстанавливает один исследовательский образец S97 по зафиксированным результатам. Проверка второй команды на произвольной видимой статье возможна отдельно, заменив конвейер перенаправлением стандартного ввода из текстового файла. Короткий текст или текст без сообщения может дать отказ, возможны и ложные срабатывания.

## Повторение модельной части

Здесь W — корневой каталог предыдущего опыта со словарями joint и editor. Сначала нужны [S89 и S89-E](../meaning_joint/REPRODUCE.md). Также нужны два снимка локальных моделей [RU→EN](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en) и [EN→RU](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru). Окружение, C и M те же, что выше. O выбирайте пустым, чтобы первый запуск не использовал прошлый граф. Команды сохраняют результаты за пределами репозитория.

~~~bash
W=/workspace/scratch/m87/refs
O="$W/pivot-reproduction"
mkdir -p "$O"
G="$O/graph.json"
python -B -m research.meaning_pivot.plain "$C" "$W" "$O/plain.json"
python -B -m research.meaning_pivot.prepare "$C" "$W" "$M" "$G" "$O/closure.json"
python -B -m research.meaning_pivot.measure "$C" "$W" "$M" "$G" "$O/known.json"
python -B -m research.meaning_pivot.external "$C" "$W" "$M" "$G" "$O/beam.json" beam --known "$O/known.json"
python -B -m research.meaning_pivot.extended "$C" "$W" "$M" "$G" "$O/extended.json"
python -B -m research.meaning_pivot.index_cost "$C" "$W" "$M" "$G" "$O/index_cost.json"
python -B -m research.meaning_pivot.cold "$C" "$W" "$M" "$G" "$O/cold.json" --known "$O/known.json"
python -B -m research.meaning_pivot.external "$C" "$W" "$M" "$G" "$O/free.json" free --known "$O/known.json"
python -B -m research.meaning_pivot.extended_external "$C" "$W" "$M" "$G" "$O/extended_beam.json" \
  --known "$O/extended.json"
~~~

Воспроизведение сравнивает выбор простого способа с сохранённым plain.json, статьи S89 читает из исходных отчётов в репозитории. Новые переводы добавляются только в G, где ключ определяется точной фразой и направлением. Внешние воздействия вычисляются после фиксации отправленных строк. Программа cold повторяет передачу первой выбранной статьи без этого кэша. В index_cost перед каждой статьёй очищаются все ответы переводчиков, общими остаются загруженные в память модели. Длительности отдельных этапов в step, поиска вариантов в lookup, отдельно первое создание объектов моделей в startup. Для оценки времени построения графа до заданной глубины следует суммировать step до неё включительно. Время подготовки вариантов не измеряется.

[Свободные пересказы](retold.json) подготовлены ассистентом в одну попытку по русским редакциям из samples.json. Во внешнем отчёте фиксируется хеш пересказа, а перед чтением проверяется хеш отправленного документа. Исходники принадлежат [участникам Викиновостей](../abstract_s84/CORPUS.md), лицензия CC BY 2.5. Пересказы предназначены для оценки и могут содержать неточности.

## Уточнения S97-J и S97-J2

Для этих двух расчётов использовался граф сразу после extended. Его функции разрешают только уже известные преобразования. Снимок ссылочных метаданных в отчёте будет отличаться при запуске на более позднем графе с дополнительными записями. Числа и маски при тех же преобразованиях должны совпасть. Ключ --spaced-quotes относится к внутреннему разбору английского текста и передаётся обеим сторонам.

~~~bash
python -B -m research.meaning_pivot.boundary "$C" "$W" "$G" "$O/boundary.json" \
  --baseline "$O/extended.json"
python -B -m research.meaning_pivot.boundary "$C" "$W" "$G" "$O/quote.json" \
  --baseline "$O/boundary.json" --spaced-quotes
python -B -m research.meaning_pivot.stats "$O/boundary.json"
python -B -m research.meaning_pivot.stats "$O/quote.json"
python -B -m research.meaning_pivot.cost_table "$O/index_cost.json"
python -B -m research.meaning_pivot.diagnostics "$C" "$W" "$G" "$O/diagnostics.json"
~~~

В следующем примере только программа подготовки исследовательского образца знает, что выбран номер 37 и откуда взят документ. Читателю передаётся весь видимый текст, без прежней разбивки или маркировки. Заранее согласованы способ, ширина, глубина и ключ.

~~~bash
python -B -m research.meaning_pivot.sample "$C" ru-3546 \
  --report research/meaning_pivot/quote.json --depth 4 --bits 8 --seed 2027 --value 37 \
  | python -B -m research.meaning_pivot.read --models "$M" --mode skip \
      --limit 4 --bits 8 --seed 2027 --spaced-quotes
~~~

Сопоставление разных источников правок и ширин отдельно описано в [S97-Q](QUALITY.md).

В прогонах S97 использовались Python 3.12.14, NumPy 2.3.5, PyTorch 2.8.0+cpu, Transformers 4.57.6 и SentencePiece 0.2.3. Стандартный вызов для T*, если не использовать словарь готовых ответов, выглядит так.

~~~python
from pathlib import Path
from wassermark.abstract_code import split
from wassermark.encoders import Translator

translator = Translator(Path("/workspace/scratch/models/ru-en"))
def translate_visible(text):
    phrases = translator.translate(split(text), batch_size=12, max_new_tokens=160, beams=1)
    return " ".join(" ".join(phrase.split()) for phrase in phrases)
~~~

U* так же читает целую видимую строку с моделью en-ru. Внутренний F читателя применяется к отдельной строке без промежуточного деления. В частности, указанные параметры токенизатора, модели, разбиения и генерации нужно различать при сравнении с другими инструментами.
