# Локальные модели редактора «Вассермарк»

Для записи сообщения нужны 14 файлов, всего 440 096 750 байт (около 420 МиБ).
Для чтения модели не нужны. Веса UDPipe разрешают некоммерческое
использование. У графа несколько словарных источников с разными условиями.
См. [авторов и лицензии](NOTICE.md). Храните личную копию вне Git.

## Установка и запуск

Все команды выполняются из корня проекта. Пример для Linux x86-64 с Python
3.12 и CPU. Для установки зависимостей нужен интернет или локальная коллекция
пакетов. Восстановление из архива, проверка и сам редактор работают локально.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[studio]'
MODELS="$HOME/.local/share/wassermark/models"
BACKUP="$HOME/wassermark-weights.tar.gz"
python scripts/studio_models.py restore "$MODELS" --archive "$BACKUP"
python scripts/studio_models.py check "$MODELS" --smoke
python -m wassermark.meaning_app --models "$MODELS" --host 127.0.0.1 --port 3000
~~~

Откройте [локальную страницу](http://127.0.0.1:3000/). После установки
эквивалентная команда запуска — `wassermark-studio --models "$MODELS"`.
Если каталог уже восстановлен, при следующем запуске достаточно активировать
окружение и запустить приложение. Для `check` без флага `--smoke` хватает
стандартной библиотеки Python 3.11+. Флаг добавляет разбор двух предложений
на русском и английском, проверку перестановок, ранжирования и оценок ruT5.

## Если есть каталог вместо архива

Вместо команды `restore` выполните **один** вариант `build`. Для назначения
выберите новый или пустой каталог. Сборка проходит во временном каталоге
рядом с ним. После сверки всех файлов готовый каталог устанавливается целиком.

~~~sh
SRC="$HOME/wassermark-source"
python scripts/studio_models.py build "$MODELS" --source "$SRC"
~~~

По умолчанию сеть отключена. В `SRC` нужны следующие файлы.

| Путь в исходном каталоге | Происхождение |
|---|---|
| `graph.json` | Граф S87, 5 361 связь лемм |
| `rank.safetensors` | Параметры S93 после второй эпохи |
| `tiny2/` | Шесть файлов RuBERT-tiny2 по [списку](../meaning_capacity/models.json) |
| `parser/english-ewt.udpipe`, `parser/russian-syntagrus.udpipe` | UDPipe UD 2.5, выпуск 191206 |
| `rut5-ct2/`, `spiece.model` | Три файла CTranslate2 int8 и исходная модель SentencePiece |

Можно указать исходный каталог с символьными ссылками. Сборщик копирует
содержимое только перечисленных файлов, добавляет `NOTICE.md` и оставляет
за пределами сборки журналы, другие модели, библиотеки, статьи и корпуса.
Правила [S96](../meaning_constructions/REPRODUCE.md) уже входят в пакет
и используют русский UDPipe. Материалы исследования S96, модели инфиллинга
и дополнительные параметры `transfer.safetensors` для запуска не нужны.

Для локальной конверсии вместо готовых `rut5-ct2/` и `spiece.model` положите
в `SRC/ru-t5/` пять исходных файлов из раздела `rut5`
[манифеста](../meaning_capacity/models.json). Когда есть только два
авторских файла S87 и S93, следующий вариант загрузит остальные открытые
оригиналы с Hugging Face и GitHub. Загрузка включается только флагом
`--download`. Аккаунт и токен не требуются.

~~~sh
python -m pip install 'protobuf==7.37.1' 'numpy==2.3.5' 'sentencepiece==0.2.3' 'tokenizers==0.22.2'
python scripts/studio_models.py build "$MODELS" --source "$SRC" --download
~~~

Для конверсии установите указанные версии перед сборкой, даже если исходники
уже есть локально. Оставьте около 1,5 ГиБ под временные файлы и результат.
Конверсия соответствует [S87](../meaning_lab/RESULTS.md), CTranslate2 4.9.5,
Transformers 4.57.6, квантование int8. Размер и SHA-256 исходных файлов
проверяются до загрузки модели в память, а [выходные файлы и UDPipe](models.json)
сверяются перед установкой. При несовпадении хотя бы одного байта сборка
завершается ошибкой. Если платформа даёт другую версию двоичных весов,
используйте проверенную локальную копию `rut5-ct2/` и `spiece.model`.

Для создания личной копии выберите свободное имя. В архиве только 14 файлов
моделей и уведомление о лицензиях. Скрипт не отправляет архив в сеть.

~~~sh
python scripts/studio_models.py pack "$MODELS" --archive "$BACKUP"
sha256sum "$BACKUP"
~~~

## Как получить два авторских файла

Публичной ссылки на точные параметры S93 в проекте нет. Чтобы восстановить
известную версию без обучения, скопируйте из личного каталога экспериментов
`graph.json` и `rank/rank.safetensors` в корень `SRC`. Сборщик проверит их по
[манифесту](../meaning_capacity/models.json) до первого сетевого запроса.
Без этих файлов или ранее собранного архива нельзя обещать побайтовое
воспроизведение. Ниже приведён отдельный путь для повторения исследований.

### Граф S87

Подготовьте вне Git рабочий каталог `WORK`, два файла Parquet и каталог
`S70` с базами `ruwordnet.db` и `wikiwordnet.db` по
[описанию словарей](../inline_s70/RESOURCES.md). Для обоих наборов нужен
файл `data/train-00000-of-00001.parquet` закреплённой версии.

* `NMT` — [очищенный Leipzig](https://huggingface.co/datasets/fyaronskiy/ru-paraphrase-NMT-Leipzig-cleaned/tree/c3556fbb55ea7b9d27aa56cec2c985d3481bd0ff/data).
  SHA-256 `d2f59c343b79ab073b280352ddc3acbd644555bd36215e1928bca15c31ab192d`.
* `SYN` — [словарь синонимов](https://huggingface.co/datasets/d0rj/russian-synonyms/tree/adf2c5bccd7e803d4bb1baaf01a160a532b505c8/data).
  SHA-256 `b8ad0e2e4f90bffb496c797f115e7febc8367ca9442adb85df3b2f3414256430`.

~~~sh
python -m pip install 'pyarrow==27.0.0'
mkdir -p "$WORK" "$SRC"
python -m research.meaning_lab.mine "$NMT" "$WORK/spans.json"
python -m research.meaning_lab.graph "$WORK/spans.json" "$S70" "$SRC/graph.json" "$SYN"
sha256sum "$WORK/spans.json" "$SRC/graph.json"
~~~

Сверьте обе суммы с [результатами S87](../meaning_lab/RESULTS.md).
Таблица `spans.json` понадобится только при обучении.

### Ранжировщик S93

Для отдельного опыта на машине с CUDA положите в `BASE` шесть файлов
из [манифеста RuBERT-tiny2](../meaning_ranking/model.json) и копию `NMT`
под именем `train.parquet`. [Обучение](../meaning_ranking/train.py) проверяет
их и пытается дозагрузить отсутствующие или повреждённые файлы. Укажите
абсолютные пути и новый каталог для выхода.

~~~sh
ROOT="$PWD"
mkdir "$WORK/rank"
(
  cd "$WORK/rank" || exit 1
  PYTHONPATH="$ROOT" python - "$BASE" "$WORK/spans.json" <<'PY'
from pathlib import Path
import sys
from research.meaning_ranking.train import run
run(Path(sys.argv[1]), Path(sys.argv[2]))
PY
)
sha256sum "$WORK/rank/rank.safetensors"
~~~

В [исходном запуске](../meaning_ranking/run.json) использованы Tesla T4,
PyTorch 2.11.0+cu130, seed 930071 и две эпохи. Повторное обучение может
дать другой файл даже с тем же seed. Только если SHA-256 совпадает с
`e54ac1a8dc17fdab05c6aef898a1257b52f4f734e671d1242379bf8a08711172`,
скопируйте `rank.safetensors` в корень `SRC` и запускайте сборку.
