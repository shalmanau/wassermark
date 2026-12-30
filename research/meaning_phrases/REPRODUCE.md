# Воспроизведение S103

Запуск из корня проекта в окружении [S96](../meaning_constructions/REPRODUCE.md). Нужны те же pymorphy3, словари для русского языка, модель SynTagRus UD 2.5 для ufal.udpipe и pyarrow. Использован один вычислительный поток CPU. Для настоящего сообщения читатель не нуждается в профиле. У модели UDPipe есть ограничение на коммерческое применение. Программа не загружает файлы по сети.

## Исходники

- Переменные `TRAIN` и `SPANS` указывают на [NMT-Leipzig](https://huggingface.co/datasets/fyaronskiy/ru-paraphrase-NMT-Leipzig-cleaned/blob/c3556fbb55ea7b9d27aa56cec2c985d3481bd0ff/data/train-00000-of-00001.parquet) и таблицу, полученную [извлечением S87](../meaning_lab/mine.py).
- В `NETS` нужны [словари S70](../inline_s70/RESOURCES.md) с исходным написанием имён файлов ruwordnet.db и wikiwordnet.db. В `SYN` — [Parquet русских синонимов](https://huggingface.co/datasets/d0rj/russian-synonyms/tree/adf2c5bccd7e803d4bb1baaf01a160a532b505c8/data). Контрольные суммы ресурсов встроены в census.py. Кандидаты поступают только из SPANS. Сверка с лексическими источниками учитывает совпадение нормализованной фразы с леммой целиком, без образования новых форм.
- Путь `S84` ведёт к [двум корпусам Викиновостей](../abstract_s84/REPRODUCE.md). Каталог `UD` содержит три файла ru_NAME-ud-test.conllu из ревизии r2.16. Названия NAME — gsd, syntagrus и taiga. Источники и условия использования — [GSD](https://github.com/UniversalDependencies/UD_Russian-GSD/tree/r2.16) (CC BY-SA 4.0), [SynTagRus](https://github.com/UniversalDependencies/UD_Russian-SynTagRus/tree/r2.16) (CC BY-NC-SA 4.0), [Taiga](https://github.com/UniversalDependencies/UD_Russian-Taiga/tree/r2.16) (CC BY-SA 4.0). Используется только поле text. Предыдущие выборки S96 исключаются при повторном отборе по тем же ревизиям.
- Переменная `WORK` указывает на каталог вне Git. Там сохраняются локальные статистики, строки тренировочных кандидатов, выбранные статьи и полные пары для вычитки. Профиль предложения вариантов содержит только компоненты и агрегированные статистики обучения. Ни один пользовательский вход или отложенный фрагмент для его построения не требуется.

## Получение статистики

~~~bash
R=research/meaning_phrases
export WASSERMARK_UDPIPE=/path/to/udpipe-models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
mkdir -p "$WORK"
python -m research.meaning_phrases.census "$SPANS" "$NETS" "$SYN" "$WORK/census.json" "$WORK/census_summary.json"
python -m research.meaning_phrases.profile "$TRAIN" "$WORK/census.json" "$WORK/profile_raw.json" "$WORK/profile_summary.json"
python -m research.meaning_phrases.pack "$WORK/profile_raw.json" "$WORK/phrase_contexts.json" "$WORK/pack_summary.json"
export WASSERMARK_PHRASES="$WORK/phrase_contexts.json"
python -m pytest -q tests/test_meaning_phrases.py
~~~

Полный профиль нужен только для абляций. Развёртывать его целиком незачем. Любая частота из 3512 выбранных пар, не совпавшая с первой таблицей, прервёт сборку. Дубликаты тренировочных строк для монолингвальной частоты удаляются по хешу нормализованного оригинала. Ближайшие соседние леммы сериализуются только после трёх наблюдений. Ограничения на размеры гистограмм указаны в profile.py. Сверять число рёбер, SHA-256 исходных и выходных данных. Время и максимальная память зависят от окружения.

## Новые тексты и основная проверка

Исходники и тесты предшествующего S96 восстанавливают обе прежние выборки UD, чтобы исключить их при выборе. Их полные предложения и набор новых фраз остаются локально. Порядок проверок и хеши модуля до раскрытия приведены в [плане](PLAN.md). SHA-256 вновь полученного transfer_corpus.json — `6f9e421171ac5e5b87820dc86664016e5e384babf0b3127a3fdb016b8c39108a`.

~~~bash
python -m research.meaning_constructions.transfer "$UD" "$S84/corpus.json" "$WORK/old.json"
python -m research.meaning_constructions.extra "$UD" "$S84/corpus.json" "$S84/check.json" "$WORK/extra.json"
python -m research.meaning_phrases.transfer "$UD" "$S84/corpus.json" "$S84/check.json" "$WORK/transfer_corpus.json"
python -m research.meaning_phrases.diagnostic "$WORK/profile_raw.json" "$WORK/diagnostic.json"
cmp "$R/diagnostic.json" "$WORK/diagnostic.json"
python -m research.meaning_phrases.overlap "$TRAIN" "$WORK/overlap.json" "$S84/corpus.json" "$S84/check.json" "$WORK/old.json" "$WORK/extra.json" "$WORK/transfer_corpus.json"
cmp "$R/overlap.json" "$WORK/overlap.json"

for tag in dev aux transfer; do
    case "$tag" in
      dev) set -- "$S84/corpus.json" "$S84/check.json" ;;
      aux) set -- "$WORK/old.json" "$WORK/extra.json" ;;
      transfer) set -- "$WORK/transfer_corpus.json" ;;
    esac
    python -m research.meaning_phrases.pilot "$WASSERMARK_PHRASES" "$WORK/$tag.json" "$WORK/${tag}_pairs.json" "$@"
    python -m research.meaning_phrases.review "$WORK/$tag.json" "$WORK/${tag}_pairs.json" "$WORK/${tag}_blind.json" --grades "$R/${tag}_grades.json" --output "$WORK/${tag}_review.json"
    python -m research.meaning_phrases.marginal "$WORK/$tag.json" "$WORK/${tag}_pairs.json" "$R/${tag}_grades.json" "$WORK/${tag}_marginal.json"
    cmp "$R/${tag}_review.json" "$WORK/${tag}_review.json"
    cmp "$R/${tag}_marginal.json" "$WORK/${tag}_marginal.json"
done
~~~

В `pilot` сверять пары по полю pairs_sha256, состав источников и счётчики по документам. Время и максимальная память зависят от окружения. В компактном режиме строки frequency, similar и supported отчёта вычитки охватывают только предложения строгого режима. Для самостоятельного сравнения этих фильтров обязательна отдельная диагностика.

~~~bash
python -m research.meaning_phrases.pilot "$WORK/profile_raw.json" "$WORK/ablation.json" "$WORK/ablation_pairs.json" "$WORK/transfer_corpus.json" --diagnostic --ablation 40
python -m research.meaning_phrases.review "$WORK/ablation.json" "$WORK/ablation_pairs.json" "$WORK/ablation_blind.json" --grades "$R/ablation_grades.json" --cap 100 --output "$WORK/ablation_review.json"
python -m research.meaning_phrases.compare "$WORK/profile_raw.json" "$WORK/ablation.json" "$WORK/ablation_pairs.json" "$R/ablation_grades.json" "$WORK/ablation_auc.json" --cap 100
for tag in review auc; do cmp "$R/ablation_$tag.json" "$WORK/ablation_$tag.json"; done
~~~

Для собственной вычитки сначала запустить review без `--grades` и `--output`. Подборка blind содержит номер, оригинал и правку, без происхождения, цен и статистики. В текстовом файле по порядку нужен один восьмеричный разряд на пару. Сложить 4 за сохранённый смысл, 2 за грамматику и 1 за естественность. При втором запуске review передать путь к этому файлу в `--grades` и добавить `--save-labels` с путём, куда сохранить локальные метки и хеши. Программа принимает также готовый JSON. Для каждой повторной строки сохраняется первая оценка. Отчёт сопоставляет SHA-256 всего набора пар и каждой редакции, нумерация предложений с нуля.

## Сравнение ранних версий

Патчи first.diff и second.diff действуют **отдельно** на итоговый исходник в копии. Каждый восстанавливает полную раннюю версию. Хеши именно восстановленных файлов приведены в [плане](PLAN.md). В окружении нужен приоритет PYTHONPATH. Вспомогательные файлы модуля research остаются общими. Вариант «first» без опции diagnostic используется только для времени и проверки полноты компактного режима.

~~~bash
for rev in first second; do
    mkdir -p "$WORK/$rev/wassermark"
    cp src/wassermark/*.py "$WORK/$rev/wassermark/"
    patch "$WORK/$rev/wassermark/meaning_phrases.py" < "$R/$rev.diff"
    sha256sum "$WORK/$rev/wassermark/meaning_phrases.py"
    PYTHONPATH="$WORK/$rev:$PYTHONPATH" python -m research.meaning_phrases.pack "$WORK/profile_raw.json" "$WORK/$rev.json" "$WORK/$rev-pack.json"
done
(
    export PYTHONPATH="$WORK/first:$PYTHONPATH"
    python -m research.meaning_phrases.pilot "$WORK/profile_raw.json" "$WORK/first-pilot.json" "$WORK/first_pairs.json" "$S84/corpus.json" "$S84/check.json" --diagnostic
    python -m research.meaning_phrases.pilot "$WORK/first.json" "$WORK/first_speed.json" "$WORK/first_strict.json" "$S84/corpus.json" "$S84/check.json"
    python -m research.meaning_phrases.review "$WORK/first-pilot.json" "$WORK/first_pairs.json" "$WORK/first_blind.json" --grades "$R/first_grades.json" --output "$WORK/first_review.json"
    python -m research.meaning_phrases.compare "$WORK/profile_raw.json" "$WORK/first-pilot.json" "$WORK/first_pairs.json" "$R/first_grades.json" "$WORK/first_auc.json"
    python -m research.meaning_phrases.coverage "$WORK/profile_raw.json" "$WORK/first_pairs.json" "$WORK/role_blind.json" --prior "$R/first_grades.json" --grades "$R/role_grades.json" --output "$WORK/role.json"
    for tag in first_review first_auc role; do cmp "$R/$tag.json" "$WORK/$tag.json"; done
)
(
    export PYTHONPATH="$WORK/second:$PYTHONPATH"
    for tag in dev2 aux2; do
        case "$tag" in
            dev2) set -- "$S84/corpus.json" "$S84/check.json" ;;
            aux2) set -- "$WORK/old.json" "$WORK/extra.json" ;;
        esac
        python -m research.meaning_phrases.pilot "$WORK/second.json" "$WORK/$tag.json" "$WORK/${tag}_pairs.json" "$@"
        python -m research.meaning_phrases.review "$WORK/$tag.json" "$WORK/${tag}_pairs.json" "$WORK/${tag}_blind.json" --grades "$R/${tag}_grades.json" --output "$WORK/${tag}_review.json"
        cmp "$R/${tag}_review.json" "$WORK/${tag}_review.json"
    done
)
~~~

У первой версии ожидается [first_pack.json](first_pack.json), у второй [pack2.json](pack2.json). Сверить хеши набора пар из first-pilot.json и first_speed.json с [первой диагностикой](first.json) и [компактной версией](first_speed.json). Если отфильтровать на первом прогоне только строки с истинным audit.strict, их ID по порядку полностью совпадут с ID первого компактного режима.
