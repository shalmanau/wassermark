# Банк S69 и повторение

Все расчёты S69 без сетевых обращений. В репозитории сохранены
[числа, имена и QID](names.csv) (SHA-256
c6530881c7f8e741ae7aedb5f60b7628d3d1cd794bc3d595bf0cd6be3a948202)
и сгенерированные ответы, без справочного PDF, весов или пользовательского
материала. Идентификаторы и русские подписи происходят из [структурированных
данных Wikidata CC0](https://www.wikidata.org/wiki/Wikidata:Licensing).
Английские названия и номера сверены по двум независимым представлениям
таблицы. Учебная задача использует определение атомного номера
[Gold Book IUPAC](https://doi.org/10.1351/goldbook.A00499) и
баланс зарядов протонов и электронов.

## Контроль источников

Исходные файлы в отдельном каталоге, точные контрольные суммы записаны
в [source.py](source.py).

- table.pdf — [IUPAC Periodic Table of the Elements, 4 May 2022](https://iupac.org/wp-content/uploads/2022/07/IUPAC_Periodic_Table-04May22_CRA.pdf),
  упорядоченные номера 1…118, символы и английские названия.
- pubchem.json — [PubChem Periodic Table](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON).
  Две явные разницы в названиях — aluminium/aluminum и caesium/cesium.
- wiki.tsv — XML-ответ конечной точки https://query.wikidata.org/sparql
  на следующий запрос (при запросе format=tsv фактически вернулся XML).
  Нужны только строки с номером 1…118, на каждый номер ровно одна.

~~~sparql
SELECT ?el ?z ?elLabel WHERE {
  ?el wdt:P31 wd:Q11344 ; wdt:P1086 ?z .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "ru" }
} ORDER BY ?z
~~~

Проверка локальных файлов возможна через pdftotext и команду

~~~sh
python -m research.examples_s69.source "$REFERENCES" /tmp/s69.csv
cmp /tmp/s69.csv research/examples_s69/names.csv
~~~

Изменившиеся внешние справочники можно проверить с флагом --refreshed
в отдельном файле. Снимок опыта остаётся прежним. Принятые варианты
падежей, йод/иод и варианты английского написания явно заданы
в [answer.py](answer.py). Это конечный справочник, не общий анализатор
наименований.

## Численные проверки без переводчиков

Из корня репозитория в том же окружении Python, на одном потоке.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q research/examples_s69/test_code.py
python -m research.examples_s69.audit /tmp/s69
~~~

Второй запуск строит короткую и техническую таблицы последовательно,
проверяет все предусмотренные окрестности 24 исходных множеств, выдаёт
numerical.json. Время и RSS зависят от машины. Для повторной обработки
[сохранённых текстов](outputs.json) служит [recheck.py](recheck.py).

~~~sh
python -m research.examples_s69.recheck
~~~

## Новый перевод или новая разметка

Создание пакетов без вывода меток в текст. В исходной проверке на один
пакет приходился один агент. Опубликованные ответы проверяющих повторно
не считаются независимыми.

~~~sh
python -m research.examples_s69.trial /tmp/s69/blind
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for lang in ru en; do
    python -m research.examples_s69.trial /tmp/s69/marian-$lang.json --lang "$lang" --weights "$MODEL_DIR"
done
python -m research.examples_s69.audit /tmp/s69 --translations /tmp/s69
~~~

Последняя команда требует grades.json от каждого проверяющего.
Папки ru-en и en-ru должны содержать веса с проверяемыми
[контрольными суммами S64](../semantic_s64/weights.json).
Вручную написанные `retell` и `translated` следует читать как независимые от ключа
ответы **агентов**. Это не оценки людей. Параметры перевода записаны в
[summary.json](summary.json). В исходных метаданных снимка revision=null,
файлы проверены по байтам. Для разметчиков применялись те же имена
полей, но только в своих четырёх записях, без знания скрытых меток.
