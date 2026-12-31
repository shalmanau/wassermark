# Проверка четырёх букв, фиксация варианта

Версия `74c92a0`, контроль `ddc5ad4`. 31 декабря 2026 года, до первого
применения редактора к новым статьям. [План](PLAN.md) и
[код алфавитов](../meaning_alphabets/PLAN.md).

На [78 статьях разработки](dev.json) точное чтение поднялось с 63 до
73 (без потери прежних статей), на тех же 63 было 946 правок, стало
666, минус 29,6%. На прежних открытых 40 стало 31 вместо 24, на общих
потребовалось 252 изменения вместо 363. В одной из 93 подстановок
другого слова получен ложный ответ. Эти наблюдения не являются
независимой проверкой. В [5443 чистых](negative183-18.json) статьях ровно
по тысяче слов 8 подтверждений (0,147%, интервал 0,074–0,290%),
в [других 20 тысячах](negative183-17.json) — 22 (0,110%, 0,073–0,167%).
Обе наблюдаемые доли ниже 0,2%, но на тысяче слов верхняя граница выше.

В [части 14](PLAN.md) 1737 подходящих текстов. SHA-256 файла
`d2ad352beecb92765110e57e8ee9409f4ffe03ff9e4b6ec0640840dec748db18`,
JSONL из 40 статей при seed 18314
`137304fee55eacda9fac6f8e098f0924cb175effcc6dc951b13049ab3bf10583`.
Считаем на основном случайном сообщении из четырёх строчных латинских
букв. Ради совместимости карточек его имя в файлах этой серии — raw0.
В S181 этим же ключом назывались произвольные 32 бита. В данной серии
их имя — binary. Разделяем метрики этих двух задач. Дополнительно к
плану повторяем фиксированную строку test. Независимой единицей служит
статья, сравниваются равные нагрузки. Передачу после правок не засчитываем
по исходным словам или с подсказкой.

~~~sh
python -m research.meaning_native.dataset "$RU14" lettersTest.jsonl --exact --seed 18314 --size 40
python -m research.meaning_letters.run "$RUNTIME" lettersTest.jsonl lettersFinal
mkdir previous
git archive ddc5ad4 src/wassermark | tar -xf - -C previous
PYTHONPATH=previous/src:. python -m research.meaning_letters.run "$RUNTIME" lettersTest.jsonl lettersOld --only raw0
python -m research.meaning_native.panels lettersTest.jsonl lettersFinal lettersOld roundThree --peer --seed 183141
python -m research.meaning_letters.report lettersFinal lettersOld report.json --panels roundThree
python -m research.meaning_native.challenge lettersFinal natural.json --panels roundThree --letters
python -m research.meaning_native.negative "$RU17" negative183-17.json --skip 45000
python -m research.meaning_native.negative "$RU18" negative183-18.json --skip 0 --count 10000 --exact
~~~
