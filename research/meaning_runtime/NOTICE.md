# Вассермарк · источники моделей редактора

Личная резервная копия для локального некоммерческого использования.
Сохраните это уведомление вместе с файлами. Разрешение на публикацию
всего комплекта или коммерческое применение не установлено.

## UDPipe

Модели [ÚFAL, Карлов университет](https://ufal.mff.cuni.cz/udpipe/1/models#universal_dependencies_25_models),
Milan Straka и Jana Straková, Universal Dependencies 2.5, выпуск 191206.
Русская SynTagRus и английская EWT взяты из
[зеркала jwijffels](https://github.com/jwijffels/udpipe.models.ud.2.5/tree/17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206).
Изменены только имена файлов. Модели распространяются по
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Применяется ограничение на коммерческое использование.
Исходные [банки деревьев UD 2.5](https://hdl.handle.net/11234/1-3105)
подготовлены участниками Universal Dependencies. Работа поддержана
LINDAT/CLARIN, проект LM2015071.

## ruT5 и RuBERT

David Dale (cointegrated). В карточках обеих версий указана лицензия MIT.
[RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae)
используется с исходными весами и токенизатором.
[ruT5-base-paraphraser](https://huggingface.co/cointegrated/rut5-base-paraphraser/tree/9577830daa0775b14330b110a30376f5988ecd4f)
переведена в формат CTranslate2 4.9.5 с квантованием int8.
Файл SentencePiece взят из той же версии без изменений.

MIT License

Copyright (c) David Dale (cointegrated)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Граф S87 и параметры ранжировщика S93

Авторские результаты опытов проекта «Вассермарк». В S93 дообучены слои
RuBERT-tiny2 и две головы. S87 содержит агрегированные связи лемм.
Использованы следующие источники.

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

В комплект не входят исходные корпуса, словарные базы и статьи.
