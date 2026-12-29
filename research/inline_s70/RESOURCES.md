# S70. Локальное окружение

Ни эксперимент, ни проверка результатов не отправляют абзацы, оценки или ключи во внешние службы. В репозитории нет копий словарей, корпусов и обученных весов. Ниже указаны ресурсы для отдельной некоммерческой исследовательской репликации. [resources.py](resources.py) сверяет SHA-256 файлов до чтения, так же проверяется модель UDPipe в [S56](../prose_variants/syntax.py).

* Python 3.12. В дополнение к окружению проекта использованы pymorphy3 2.0.6, pymorphy3-dicts-ru 2.4.417150.4580142 на данных [OpenCorpora](https://opencorpora.org/), msgpack 1.2.4, NumPy 2.3.5 и ufal.udpipe 1.4.0.1. Лемматизация и согласование детерминированы в этих версиях.
* UDPipe. [Russian SynTagRus UD 2.5](https://github.com/jwijffels/udpipe.models.ud.2.5/tree/17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206), файл модели для русского SynTagRus из этого выпуска под именем `russian-syntagrus.udpipe`. [Условия ÚFAL](https://ufal.mff.cuni.cz/udpipe/1/models) предусматривают некоммерческое использование. Модель и обучающие данные не включены в продукт. Стилистическая цена основана на сглаженных частотах тегов и дуг [M5](../prose_model/M5_PLAN.md). Агрегаты для части A тренировочных данных UD Russian SynTagRus r2.17 под CC BY-NC-SA 4.0 воспроизводит `python -m research.prose_model.order /path/to/ud_counts.json.gz`. Это отдельная подготовка с загрузкой опубликованной части корпуса. Анализ использует готовый файл.
* [Slovnet](https://github.com/natasha/slovnet) 0.6.0 и [Navec](https://github.com/natasha/navec) 0.10.0 из [Natasha](https://github.com/natasha/natasha) 1.6.0. Из дистрибутива берутся только новостные модели синтаксиса и морфологии и словные векторы. Библиотеки MIT. Сегментация общая с UDPipe для прямого сравнения дуг, поэтому razdel, хотя и установлен, не используется как третий анализатор.
* [RuWordNet](https://ruwordnet.ru/en) 2021, CC BY-SA 4.0, снимок базы из [Python RuWordNet, выпуск 0.0.4](https://github.com/avidale/python-ruwordnet/releases/download/0.0.4/ruwordnet-2021.db), SHA-256 584892becc590ab287aa5eb407204962f8ccb58283482fbbbe9e1a75b6d1bd53. Сохраняется под именем `ruwordnet.db`. [Wiki-Ru-WordNet 1.0.3](https://pypi.org/project/wiki-ru-wordnet/1.0.3/) использован в виде SQLite-базы `wiki_ru_wordnet/database/wikiwordnet.db` из исходного архива с SHA-256 1c7d55a309f0813cf0dba1db7c814a3742fe7191e6b37ddf3293b6e8ea0b3ac8. Условия исходных словарных данных [русского Викисловаря](https://ru.wiktionary.org/) отличаются от лицензии на библиотеку.
* Robyn Speer, [wordfreq 3.1.1](https://pypi.org/project/wordfreq/3.1.1/), частотный список `wordfreq/data/large_ru.msgpack.gz` из wheel с SHA-256 4b1c6ecffc6198be3396d5cf871c4423ca71c907c231348d352dd54d62b97473. Оригинальный код Apache 2.0, сводка частот CC BY-SA 4.0. [Источники частот и атрибуция](https://github.com/rspeer/wordfreq#license), включая OpenSubtitles. Считываем исходные целые бины нормированной частоты. Эти частоты не используются как метрика правдивости.

## Повторение

Подготовьте каталог `D` с тремя файлами данных в корне (`ruwordnet.db`, `wikiwordnet.db`, `large_ru.msgpack.gz`). Для файлов из архивов можно извлечь только нужный элемент без выполнения кода из пакетов. Пакеты NLP можно установить в подкаталог `lib` без автоматического разрешения сторонних зависимостей. В отдельном окружении уже должны быть перечисленные выше зависимости. Значение `P` указывает на модель UDPipe, `O` на сжатую таблицу M5. Смысл переменных не связан с именами режимов оценки.

```bash
python -m pip install --no-deps --only-binary=:all: --target "$D/lib" natasha==1.6.0 razdel==0.5.0 slovnet==0.6.0 navec==0.10.0
export PYTHONPATH="$D/lib:$PWD/src:$PWD:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pytest -q research/inline_s70/test_cube.py
python -m research.inline_s70.run "$D" "$P" "$O" "$D/development.json" --development
python -m research.inline_s70.run "$D" "$P" "$O" "$D/new.json"
```

Вторая команда измерения использует уже опубликованный отложенный материал этого эксперимента. При повторении он перестаёт быть слепым для исследователя. Новую человеческую оценку эти команды не генерируют.
