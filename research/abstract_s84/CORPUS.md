# S84 · Независимый от кодов отбор прозы

## До отбора

Берём снимок Wikinews из S75. Две первые дюжины подходящих цельных статей по порядку файла, отдельно на русском и английском. Предложения определяем по знакам конца фразы, учитываем инициалы и частые сокращения. Включаем от 16 до 32 предложений с обычными концами фраз. Исключаем явные списки, технические ссылки, обрывки, повторы статей и шесть русских документов S75. Не используем заголовки при кодировании. Данные не фильтруем по ответам модели, эмбеддингам, оценкам метода, типу события и удобству сокращения. Если после отсечения дефектов статей недостаточно, описываем ослабление требований до запуска проверки. Языковые подвыборки могут описывать одни и те же события. Это пилот без гарантии независимости тем и репрезентативности.

## Зафиксированная выборка

[Снимок Fumika/Wikinews-multilingual](https://huggingface.co/datasets/Fumika/Wikinews-multilingual/tree/a77f72fe12cdba09b1d5819876520671706a1529), файл `en_and_linked_multilingual_wikinews-v1.jsonl`, 15 200 статей. По карточке поставщика лицензия [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/). Авторы статей — участники соответствующих Викиновостей, ссылки на тексты с историей правок приведены ниже. Структура абзацев преобразована в массив предложений. Как и в [S75](../inline_s75/NEWS_PLAN.md), храним статьи вне Git.

Из поля text удаляем пустые блоки и пробелы по краям блоков. Весь материал статьи должен укладываться в 16–32 сегмента по 4–65 слов, считая по пробелам, с распознанными знаками завершения. Блоки не объединяем в рамках одного предложения. Отсев ссылок, списков и обработка сокращений определены регулярными выражениями в [скрипте](corpus.py). Номер после языка в идентификаторе — индекс JSONL с нуля. Шесть документов S75 исключены по индексу. Не исключено пересечение со сторонними обучающими выборками. Порядок в файле сильно зависит от написания заголовка, многие темы связаны с гибелью людей. Разбиение автоматическое, например в en-65 граница после Sgt. ошибочна. Данные не исправляли поштучно после выбора.

| Язык | Статей | Сегментов | Слов по пробелам |
|---|---:|---:|---:|
| Русский | 12 | 254 | 4024 |
| Английский | 12 | 249 | 5272 |

## Воспроизведение

Python 3.11+, стандартная библиотека. Для локального снимка добавьте `--source /path/to/wikinews.jsonl`. Скрипт проверяет контрольную сумму исходного файла в обоих режимах.

```bash
python research/abstract_s84/corpus.py /tmp/s84/corpus.json
```

При повторной загрузке через HTTPS и обработке кэша S75 файлы побайтно совпали. SHA-256 файла `corpus.json` равна `d53e92f41a26ff8cd63d73cbdd3d7e1db2541a4104bdd99397a57e4d76b055c5`.

## Авторы и источники

- ru-98 · [Полицейский застрелился, после того как убил жену и детей](<https://ru.wikinews.org/wiki/%D0%9F%D0%BE%D0%BB%D0%B8%D1%86%D0%B5%D0%B9%D1%81%D0%BA%D0%B8%D0%B9_%D0%B7%D0%B0%D1%81%D1%82%D1%80%D0%B5%D0%BB%D0%B8%D0%BB%D1%81%D1%8F,_%D0%BF%D0%BE%D1%81%D0%BB%D0%B5_%D1%82%D0%BE%D0%B3%D0%BE_%D0%BA%D0%B0%D0%BA_%D1%83%D0%B1%D0%B8%D0%BB_%D0%B6%D0%B5%D0%BD%D1%83_%D0%B8_%D0%B4%D0%B5%D1%82%D0%B5%D0%B9>)
- ru-438 · [Британский школьник признан виновным в расовом домогательстве школьницы](<https://ru.wikinews.org/wiki/%D0%91%D1%80%D0%B8%D1%82%D0%B0%D0%BD%D1%81%D0%BA%D0%B8%D0%B9_%D1%88%D0%BA%D0%BE%D0%BB%D1%8C%D0%BD%D0%B8%D0%BA_%D0%BF%D1%80%D0%B8%D0%B7%D0%BD%D0%B0%D0%BD_%D0%B2%D0%B8%D0%BD%D0%BE%D0%B2%D0%BD%D1%8B%D0%BC_%D0%B2_%D1%80%D0%B0%D1%81%D0%BE%D0%B2%D0%BE%D0%BC_%D0%B4%D0%BE%D0%BC%D0%BE%D0%B3%D0%B0%D1%82%D0%B5%D0%BB%D1%8C%D1%81%D1%82%D0%B2%D0%B5_%D1%88%D0%BA%D0%BE%D0%BB%D1%8C%D0%BD%D0%B8%D1%86%D1%8B>)
- ru-788 · [Теракты в Брюсселе](<https://ru.wikinews.org/wiki/%D0%A2%D0%B5%D1%80%D0%B0%D0%BA%D1%82%D1%8B_%D0%B2_%D0%91%D1%80%D1%8E%D1%81%D1%81%D0%B5%D0%BB%D0%B5>)
- ru-921 · [Лидера украинской оппозиции Юлию Тимошенко отправили за решетку](<https://ru.wikinews.org/wiki/%D0%9B%D0%B8%D0%B4%D0%B5%D1%80%D0%B0_%D1%83%D0%BA%D1%80%D0%B0%D0%B8%D0%BD%D1%81%D0%BA%D0%BE%D0%B9_%D0%BE%D0%BF%D0%BF%D0%BE%D0%B7%D0%B8%D1%86%D0%B8%D0%B8_%D0%AE%D0%BB%D0%B8%D1%8E_%D0%A2%D0%B8%D0%BC%D0%BE%D1%88%D0%B5%D0%BD%D0%BA%D0%BE_%D0%BE%D1%82%D0%BF%D1%80%D0%B0%D0%B2%D0%B8%D0%BB%D0%B8_%D0%B7%D0%B0_%D1%80%D0%B5%D1%88%D0%B5%D1%82%D0%BA%D1%83>)
- ru-1633 · [В Огайо казнён убийца 2 человек](<https://ru.wikinews.org/wiki/%D0%92_%D0%9E%D0%B3%D0%B0%D0%B9%D0%BE_%D0%BA%D0%B0%D0%B7%D0%BD%D1%91%D0%BD_%D1%83%D0%B1%D0%B8%D0%B9%D1%86%D0%B0_2_%D1%87%D0%B5%D0%BB%D0%BE%D0%B2%D0%B5%D0%BA>)
- ru-2216 · [Авария «Невского экспресса» близ Бологого (2009)](<https://ru.wikinews.org/wiki/%D0%90%D0%B2%D0%B0%D1%80%D0%B8%D1%8F_%C2%AB%D0%9D%D0%B5%D0%B2%D1%81%D0%BA%D0%BE%D0%B3%D0%BE_%D1%8D%D0%BA%D1%81%D0%BF%D1%80%D0%B5%D1%81%D1%81%D0%B0%C2%BB_%D0%B1%D0%BB%D0%B8%D0%B7_%D0%91%D0%BE%D0%BB%D0%BE%D0%B3%D0%BE%D0%B3%D0%BE_(2009)>)
- ru-2382 · [Википедия заблокирована в Турции](<https://ru.wikinews.org/wiki/%D0%92%D0%B8%D0%BA%D0%B8%D0%BF%D0%B5%D0%B4%D0%B8%D1%8F_%D0%B7%D0%B0%D0%B1%D0%BB%D0%BE%D0%BA%D0%B8%D1%80%D0%BE%D0%B2%D0%B0%D0%BD%D0%B0_%D0%B2_%D0%A2%D1%83%D1%80%D1%86%D0%B8%D0%B8>)
- ru-2512 · [Великобритания планирует запретить экспорт в США препаратов, используемых для смертной казни путём инъекции](<https://ru.wikinews.org/wiki/%D0%92%D0%B5%D0%BB%D0%B8%D0%BA%D0%BE%D0%B1%D1%80%D0%B8%D1%82%D0%B0%D0%BD%D0%B8%D1%8F_%D0%BF%D0%BB%D0%B0%D0%BD%D0%B8%D1%80%D1%83%D0%B5%D1%82_%D0%B7%D0%B0%D0%BF%D1%80%D0%B5%D1%82%D0%B8%D1%82%D1%8C_%D1%8D%D0%BA%D1%81%D0%BF%D0%BE%D1%80%D1%82_%D0%B2_%D0%A1%D0%A8%D0%90_%D0%BF%D1%80%D0%B5%D0%BF%D0%B0%D1%80%D0%B0%D1%82%D0%BE%D0%B2,_%D0%B8%D1%81%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D1%83%D0%B5%D0%BC%D1%8B%D1%85_%D0%B4%D0%BB%D1%8F_%D1%81%D0%BC%D0%B5%D1%80%D1%82%D0%BD%D0%BE%D0%B9_%D0%BA%D0%B0%D0%B7%D0%BD%D0%B8_%D0%BF%D1%83%D1%82%D1%91%D0%BC_%D0%B8%D0%BD%D1%8A%D0%B5%D0%BA%D1%86%D0%B8%D0%B8>)
- ru-2875 · [Адель завоевала 5 статуэток «Грэмми»](<https://ru.wikinews.org/wiki/%D0%90%D0%B4%D0%B5%D0%BB%D1%8C_%D0%B7%D0%B0%D0%B2%D0%BE%D0%B5%D0%B2%D0%B0%D0%BB%D0%B0_5_%D1%81%D1%82%D0%B0%D1%82%D1%83%D1%8D%D1%82%D0%BE%D0%BA_%C2%AB%D0%93%D1%80%D1%8D%D0%BC%D0%BC%D0%B8%C2%BB>)
- ru-3029 · [Канберра: день открытых дверей на плотине Коттер](<https://ru.wikinews.org/wiki/%D0%9A%D0%B0%D0%BD%D0%B1%D0%B5%D1%80%D1%80%D0%B0:_%D0%B4%D0%B5%D0%BD%D1%8C_%D0%BE%D1%82%D0%BA%D1%80%D1%8B%D1%82%D1%8B%D1%85_%D0%B4%D0%B2%D0%B5%D1%80%D0%B5%D0%B9_%D0%BD%D0%B0_%D0%BF%D0%BB%D0%BE%D1%82%D0%B8%D0%BD%D0%B5_%D0%9A%D0%BE%D1%82%D1%82%D0%B5%D1%80>)
- ru-3546 · [Пал шпиль собора Парижской Богоматери](<https://ru.wikinews.org/wiki/%D0%9F%D0%B0%D0%BB_%D1%88%D0%BF%D0%B8%D0%BB%D1%8C_%D1%81%D0%BE%D0%B1%D0%BE%D1%80%D0%B0_%D0%9F%D0%B0%D1%80%D0%B8%D0%B6%D1%81%D0%BA%D0%BE%D0%B9_%D0%91%D0%BE%D0%B3%D0%BE%D0%BC%D0%B0%D1%82%D0%B5%D1%80%D0%B8>)
- ru-3633 · [В Чёрном море разбился самолет Минобороны РФ с 84 пассажирами на борту](<https://ru.wikinews.org/wiki/%D0%92_%D0%A7%D1%91%D1%80%D0%BD%D0%BE%D0%BC_%D0%BC%D0%BE%D1%80%D0%B5_%D1%80%D0%B0%D0%B7%D0%B1%D0%B8%D0%BB%D1%81%D1%8F_%D1%81%D0%B0%D0%BC%D0%BE%D0%BB%D0%B5%D1%82_%D0%9C%D0%B8%D0%BD%D0%BE%D0%B1%D0%BE%D1%80%D0%BE%D0%BD%D1%8B_%D0%A0%D0%A4_%D1%81_84_%D0%BF%D0%B0%D1%81%D1%81%D0%B0%D0%B6%D0%B8%D1%80%D0%B0%D0%BC%D0%B8_%D0%BD%D0%B0_%D0%B1%D0%BE%D1%80%D1%82%D1%83>)
- en-6 · [11-year-old boy dies after being shot in Liverpool](<https://en.wikinews.org/wiki/11-year-old_boy_dies_after_being_shot_in_Liverpool>)
- en-10 · [130 OECD countries agree to back global corporate tax rate](<https://en.wikinews.org/wiki/130_OECD_countries_agree_to_back_global_corporate_tax_rate>)
- en-12 · [20 injured in Montreal college shooting spree](<https://en.wikinews.org/wiki/20_injured_in_Montreal_college_shooting_spree>)
- en-20 · [2008 Dakar Rally cancelled over terrorist threat](<https://en.wikinews.org/wiki/2008_Dakar_Rally_cancelled_over_terrorist_threat>)
- en-41 · [30 dead in Baghdad bomb blasts, hundreds of people injured](<https://en.wikinews.org/wiki/30_dead_in_Baghdad_bomb_blasts,_hundreds_of_people_injured>)
- en-61 · [38 dead, over 180 injured as blasts rock Maharashtra town](<https://en.wikinews.org/wiki/38_dead,_over_180_injured_as_blasts_rock_Maharashtra_town>)
- en-65 · [5 dead in Chicago-area store shooting](<https://en.wikinews.org/wiki/5_dead_in_Chicago-area_store_shooting>)
- en-103 · [Al Jazeera cameraman killed in eastern Libya](<https://en.wikinews.org/wiki/Al_Jazeera_cameraman_killed_in_eastern_Libya>)
- en-115 · [Alan Turing given posthumous pardon](<https://en.wikinews.org/wiki/Alan_Turing_given_posthumous_pardon>)
- en-121 · [Alleged 9-11 conspirators will confess and plead guilty](<https://en.wikinews.org/wiki/Alleged_9-11_conspirators_will_confess_and_plead_guilty>)
- en-144 · [Amnesty International tells Iran to free imprisoned journalists](<https://en.wikinews.org/wiki/Amnesty_International_tells_Iran_to_free_imprisoned_journalists>)
- en-183 · [Armed police arrest two more 21 July bombing suspects in dramatic raids](<https://en.wikinews.org/wiki/Armed_police_arrest_two_more_21_July_bombing_suspects_in_dramatic_raids>)
