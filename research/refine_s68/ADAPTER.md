# S68. Воспроизведение записи split

Автономный модуль [adapter.py](adapter.py) для контролируемого опыта. Нужен прежний движок S50. Ключ, язык и способ проверки выбираются до текста. Это проверка наличия, без распознавания номера. У этого читателя свои результаты и калибровка. Загружать старый ответ H и выдавать его за результат генерации split нельзя.

## Упаковка

В список files сборщика добавить **имена** из [runtime.json](runtime.json), убрав дубли. Это 17 файлов вместе с прежними зависимостями S50. При уже полном S50 достаточно дополнительно взять `research/refine_s68/__init__.py`, `research/refine_s68/adapter.py` и `research/refine_s68/common.json`. Протестировано с tokenizers 0.22.2, NumPy 2.3.5 и SciPy 1.17.0. Для применения адаптера не нужны компилятор, libsodium, pyarrow, кэш контрольных документов и код аналитической части. Файл runtime.json не требуется при запуске. Пример проверки из корня проекта:

```python
import hashlib, json
from pathlib import Path
manifest = json.loads(Path("research/refine_s68/runtime.json").read_bytes())
for name, expected in manifest.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
files = sorted(set(files).union(manifest))
```

[common.json](common.json) содержит только пары нормализованного слова и ID головы, без предложений или меток. Это [список S53](../pivot_overlap/corpus.py), 1947 групп RU и 1851 EN, первая четверть прежних источников обучения. Его объём 62 899 байт, после zlib уровня 9 — 16 560. Контрольные суммы обоих исходных списков проверяет [test_adapter.py](test_adapter.py).

## Один ответ

```python
import numpy as np
from tokenizers import Tokenizer
from wassermark.lexical_pivot import Lexicon
from research.refine_s68.adapter import Writer, Reader, load_common

common = load_common(job["lang"])  # 'ru' либо 'en'
key = np.random.default_rng([8, job["key"]]).bytes(32)  # публичное число опыта
# У объекта Trial из S55 заранее установлен arm='pivot'.
trial.writer = Writer(tok, key, job["seed"], common)
# Обычный вызов модели. Затем для уже собранного текста
lex = Lexicon(Tokenizer.from_file(reader_tokenizer_path))
reader = Reader(lex, key, common)
p = reader.detect(text)
cert = reader.certify(text)
assert p == cert.clean
```

Допустим и `Reader(reader_tok, key, common)`, тогда Lexicon создаётся внутри. При проверке многих ответов удобнее один раз создать Lexicon и переиспользовать. Для токенизатора писателя подходит штатный токенизатор модели. Для читателя всегда использовать Qwen3-0.6B либо побайтно идентичный файл Qwen3-4B-Instruct-2507, SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. Проверяется также сериализация. Qwen2.5 и Fast имеют свои добавленные служебные ID, их файлы не передавать Lexicon.

Контракт `Writer.draw(prefix, options, prob)` полностью совпадает с S50. Возвращается **индекс** в options. Проходить в порядке раскрытия, включая ключевой пропуск при неполном префиксе Fast. Один новый объект на генерацию, reuse=True. Счётчики прежние. Время следующего шага зависит от контроллера и модели, ключ при выборе позиции использовать нельзя. Дополнительная работа — одна проверка членства на видимую голову и, при попадании, одно чтение предшествующего слова из уже открытой части. Чтение и пересчёт всех правок выполняются за линейное число операций над группами. Удаление проверяется точно, подстановка и вставка дают достаточные границы. `cert.worst` есть худшее из четырёх p. При ранговом контроле сравнивать его и исходное p с отдельной границей выбранного языка и ключа, без выбора выгодного порога после чтения.

Проверка [verify_qwen.py](verify_qwen.py) на четырёх траекториях S49 дала [54 912 совпавших кандидатных меток](tokenizers.json) между адаптером на токенизаторе соответствующей модели и раздельным пересчётом на Qwen3. Из них 2477 адресов отличались от базового H из-за применения split, ещё на шести шагах Fast префикс не открыт и нет адреса. Сериализации моделей после исключения только added_tokens совпали. Воспроизведение из корня проекта с подкаталогами моделей S49, без загрузки весов:

```sh
python -m research.refine_s68.verify_qwen /path/to/qwen
WM_TOKENIZER=/path/to/qwen/Qwen3-0.6B/tokenizer.json python -m pytest -q research/refine_s68/
```
