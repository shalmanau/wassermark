# Вассермарк · источники моделей редактора

Личная резервная копия для локального некоммерческого использования.
Сохраните это уведомление вместе с файлами. Разрешение на публикацию
всего комплекта или коммерческое применение не установлено.

## UDPipe

Модели [ÚFAL, Карлов университет](https://ufal.mff.cuni.cz/udpipe/1/models#universal_dependencies_25_models),
Milan Straka и Jana Straková, Universal Dependencies 2.5, выпуск 191206.
Русская SynTagRus взята из
[зеркала jwijffels](https://github.com/jwijffels/udpipe.models.ud.2.5/tree/17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206).
Изменено только имя файла. Модели распространяются по
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Применяется ограничение на коммерческое использование.
Исходные [банки деревьев UD 2.5](https://hdl.handle.net/11234/1-3105)
подготовлены участниками Universal Dependencies. Работа поддержана
LINDAT/CLARIN, проект LM2015071.

## Граф S87 и оценки формулировок

Граф содержит агрегированные связи лемм. Модель S154-L, таблицы S158
и S167 подготовлены в проекте Wassermark. В профиле замены используются
частотные признаки и собственная модель градиентного бустинга. Словари
и исходные документы обучения не входят в комплект. Открытые ресурсы
использованы для обучения, подбора пар и морфологического анализа.

* [David Dale, ru-paraphrase-NMT-Leipzig](https://huggingface.co/datasets/cointegrated/ru-paraphrase-NMT-Leipzig)
  под [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) и
  [очищенная редакция fyaronskiy](https://huggingface.co/datasets/fyaronskiy/ru-paraphrase-NMT-Leipzig-cleaned/tree/c3556fbb55ea7b9d27aa56cec2c985d3481bd0ff).
  В карточке очищенной редакции отдельная лицензия не указана.
* [RuWordNet 2021](https://ruwordnet.ru/en) под
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  [Wiki-Ru-WordNet 1.0.3](https://pypi.org/project/wiki-ru-wordnet/1.0.3/)
  и участники [русского Викисловаря](https://ru.wiktionary.org/).
  Условия исходных словарных данных применяются отдельно от лицензии библиотеки.
* [d0rj, Russian synonyms](https://huggingface.co/datasets/d0rj/russian-synonyms/tree/adf2c5bccd7e803d4bb1baaf01a160a532b505c8)
  под [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

* Участники [русской Википедии, снимок 20231101.ru](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru),
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
* [Navec](https://github.com/natasha/navec) и [Natasha](https://github.com/natasha/natasha)
  использованы для получения признаков на этапе обучения. Веса Navec
  не распространяются с редактором.

По отдельности из PyPI устанавливаются pymorphy3, pymorphy3-dicts-ru,
ufal.udpipe, numpy, bchlib, FastAPI и Uvicorn. Проверяйте условия
отдельных компонентов. Требования CC BY-NC-SA 4.0 модели UDPipe
ограничивают комплект некоммерческим использованием. Сборка не содержит
весов закрытых сервисов, RuBERT, Qwen или ruT5.

## Автономные библиотеки

Если в папке есть wheels.json, он содержит ссылки, версии и SHA-256
неизменённых колёс Python из PyPI. Условия библиотек находятся в их
файлах .dist-info. [Исходники UDPipe](https://github.com/ufal/udpipe)
распространяются по MPL 2.0. [pymorphy3](https://github.com/no-plagiarism/pymorphy3)
и [пакет словаря](https://pypi.org/project/pymorphy3-dicts-ru/) имеют
лицензию MIT, у данных [OpenCorpora](https://opencorpora.org/) действуют
условия [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Сборка предназначена для локального некоммерческого воспроизведения.
