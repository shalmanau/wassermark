# Повторение S75-B

Отдельное некоммерческое исследование. Не включайте рабочий каталог с исходными, промежуточными файлами или оценками в Git. Из внешней сети нужны только опубликованные исходные данные и зависимости. При локальном разборе они загружаются с диска. Доступ к секретам, исходным задачам пользователей и онлайн-сервису не используется.

## Версии и условия

* Python 3.12. [Окружение S70](../inline_s70/RESOURCES.md) с NumPy 2.3.5, ufal.udpipe 1.4.0.1, Natasha 1.6.0, Navec 0.10.0, Slovnet 0.6.0 и razdel 0.5.0. Для Parquet требуется pyarrow. Используются открытые общие предобученные модели и графы на универсальных тегах. Данные и словари для изменения русской лексики из S70 не нужны. Из прежних редакторов импортированы только функции разбора, представление токена, сравнение деревьев и словесное расстояние. Подстановки через собственные словари или вручную составленные выражения не вызываются.
* Точный вес UDPipe Russian SynTagRus UD 2.5 SHA-256 16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2. [Модель](https://github.com/jwijffels/udpipe.models.ud.2.5/tree/17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206) переименована в russian-syntagrus.udpipe, [некоммерческие условия ÚFAL](https://ufal.mff.cuni.cz/udpipe/1/models). Прямой вызов готового анализатора в [S56](../prose_model/trees.py), без его лексических предложений. Для моделей распознавания имён и зависимостей [Slovnet](https://github.com/natasha/slovnet) и векторов [Navec](https://github.com/natasha/navec) из пакета [Natasha](https://github.com/natasha/natasha) точные имена и SHA-256 проверяются в [morph.py](morph.py). Библиотеки MIT, никаких прав на дальнейшую публикацию текстов обучения это не подразумевает.
* [UD Russian SynTagRus r2.17, часть A](https://github.com/UniversalDependencies/UD_Russian-SynTagRus/blob/6377522610550b696fcc70d39074d2ce03da0e7b/ru_syntagrus-ud-train-a.conllu), авторы Russian SynTagRus и Universal Dependencies, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). SHA-256 72be9449d83462917410e8d156ea46daeebad06a856c13a7e8bfea636c59d97c. Считаем 4988 пар признаков ролей и морфологической структуры в обучающих предложениях, не записывая сами словоформы. Итоговый локальный order.json имеет SHA-256 897c3935924d1e00d8c67e93b20a9cee16741dfefa92e1a8ebd255c8a4bab213. Таблица отдельно в проект не включена.
* Контрольные [DaNetQA и Gazeta](../prose_topics/PLAN.md), точные адреса и контрольные суммы в указанном плане. Сохранить как DaNetQA.zip и gazeta.parquet. В карточке [Russian SuperGLUE](https://huggingface.co/datasets/RussianNLP/russian_super_glue/tree/53cb9d7f38b34c308a2eea3f4797f9edc7947d8b) указан MIT, права на отдельные статьи зависят от источников. В карточке [Gazeta](https://huggingface.co/datasets/IlyaGusev/gazeta/tree/c4d8e46f79e17c4a864a320e6773436dc28fddd8) лицензия обозначена unknown. Репликация допустима при законном доступе, опубликованы только числа.
* Для четырёхабзацных отрывков — авторы статей Викиновостей на русском языке, сопоставленные публикации [Fumika](https://huggingface.co/datasets/Fumika/Wikinews-multilingual/tree/a77f72fe12cdba09b1d5819876520671706a1529), CC BY 2.5 по карточке набора, [отбор и привязка](NEWS_PLAN.md). Сохраняйте привязку credit в локальных пакетах с изменённым порядком слов. Номер строки и диапазон для каждого отрывка доступны в [windows.json](windows.json). Нумерация строк и блоков с нуля, берутся четыре соседних элемента с индекса begin.
* S79 в [codec.py](../word_code_s79/codec.py), версия f439b4a. При изменении содержимого файла проверка отпечатка в evaluate.py требует отдельной фиксации версии.

## Команды

Запуск из корня проекта в подготовленном окружении. D — каталог со вспомогательными пакетами, P — файл UDPipe, H — каталог двух контрольных корпусов, J — новый закрытый каталог для реплики. Для получения внешних данных используются только две отдельные команды, затем расчёты локальны.

```bash
export PYTHONPATH="${D}/lib:${PWD}/src:${PWD}:${PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$J"
python -m research.inline_s75.order "$J/order.json" --download-ud
python -m research.inline_s75.fetch_news "$J"
python -m pytest -q research/inline_s75
python -m research.inline_s75.news "$D/lib/natasha/data" "$P" "$J"
python -m research.inline_s75.blind "$D/lib/natasha/data" "$P" "$J"
python -m research.inline_s75.evaluate "$J"
```

Первая команда подготовки умеет принимать локальный файл через --corpus вместо --download-ud. Перед запуском подготовьте права доступа и соответствующие файлы самостоятельно, чтобы в общую рабочую директорию не записывались тексты. Генератор слепой проверки не заменяет оценивание. Если в каждую подпапку blind помещён новый независимый grades.json по её RUBRIC.md, объедините командой `python -m research.inline_s75.review "$J"`. Сравнение нового оценщика с [изначальной разметкой](reviews.json) — отдельное наблюдение. Отпечатки исходных списков зафиксированы.

Первоначальный короткий экран и контроль были выполнены в ревизии 7c1078c, в которой ещё не уточнён перенос заглавной одиночной буквы в середину и слова на позицию числа. Контроль без сигнала не зависит от переноса. При воспроизведении из следующих версий учитывайте возможный непрямой эффект на предложения из-за изменённого регистра, исходная таблица сохранена.

```bash
python -m research.inline_s75.screen "$D/lib/natasha/data" "$P" "$J/order.json" "$H" "$J/screen.json"
python -m research.inline_s75.control "$H" "$J/screen.json" "$J/control.json"
```

Времена CPU, потребление памяти и внешние языковые оценки варьируются. В trials.json тройка noise идёт в порядке замены, вставки и удаления. Плюс обозначает правильное повторное чтение, минус отказ, восклицательный знак неверный номер. Для неудавшейся передачи noise отсутствует. При успехе с первоначальным текстом возможна нулевая цена, такой результат не означает, что исходный текст был намеренно отмечен.
