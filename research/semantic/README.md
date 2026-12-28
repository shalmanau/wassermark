# H1 · Порядок независимых пунктов

Рассматриваем только явно разрешённые перестановки. Например, сервис выдаёт 12 карточек для самопроверки без обязательной очерёдности. Кодировщик превращает каждую карточку в вектор. После симметричного отбеливания сортируем карточки по гауссовой проекции. Детектор получает сам список и ключ, повторно вычисляет оценки и считает нарушения порядка. Приём применим после произвольного генератора. Сам по себе он ничего не говорит об авторстве человека или модели.

- [Тематические вопросы XQuAD](XQUAD_RESULTS.md), [аудит](VALIDITY.md) и [внешние сравнения H5c](EXTERNAL_RUN.md).
- [Итоги H1](RESULTS.md), [интерактивная демонстрация H1 и H5b](DEMO.md) и [ограничения новизны](../smooth/PRIOR.md).
- [Предварительные критерии и ограничения](PROTOCOL.md), [уточнение сравнений и дополнительные абляции](EXTENSIONS.md).
- [Математика](THEORY.md) и [независимая экспертиза родственной H5](ASSIGNMENT_REVIEW.md).
- [Результаты пилота](pilot.json), [пилот геометрии](results/geometry_pilot.json), [естественный порядок](results/natural.json).
- [Реализация на NumPy](../../src/wassermark/semantic.py) и [модульные проверки](../../tests/test_semantic.py).

## Минимальный пример

Принимаем матрицу нормированных эмбеддингов формы (n, d) без номера позиции. Данные карточки и все ссылки на неё перемещаются вместе. Запрещены связи вида «смотри пункт 3» и смысловой порядок. В проверяемом тексте внешнюю нумерацию удаляют заранее.

```python
import numpy as np
from wassermark.semantic import detect_order, order_key, watermark_order

# X contains one independently encoded row for every complete item.
g = order_key(2027, X.shape[1])
indices = watermark_order(X, g)
outgoing_items = [items[i] for i in indices]
observed = X[indices]  # Re-encode incoming items here after any edits.
result = detect_order(observed, g)
print(result.n, result.valid, result.inversions, result.pvalue)
```

При недостаточном ранге или совпадении проекций встраивание возвращает исходный порядок, детекция — valid=False, p=1. Публичный seed служит для проверки расчётов. Уровень значимости относится к тесту с независимым случайным ключом и одной заранее выбранной группой. Для одного фиксированного ключа требуется отдельная проверка в целевом домене.

## Воспроизведение

Проверенная конфигурация — Linux x86-64 с AVX2, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Tokenizers 0.22.2, ONNX Runtime 1.32.0, PyArrow 27.0.0, PyTorch 2.8.0+cpu, Transformers 4.57.6 и pytest 9.2.0. PyTorch и Transformers необходимы для прямого использования внешнего кода в сравнении. Все расчёты здесь выполняются на одном потоке CPU. Отдельная проверка генераторов описана в [C1](../CARDS.md).

Перейдите в корень репозитория и выберите свободный каталог для открытых данных и кэша. Место по умолчанию в примере исключено из Git. Скрипт загружает только закреплённые версии. Для повторной загрузки запустите соответствующую команду ещё раз. Вспомогательные файлы кэша хранятся блоками по 512 строк.

```bash
export H1_ROOT="$PWD/runs/h1"
export H1_DIR="$PWD/research/semantic"
mkdir -p "$H1_ROOT"
python -m venv "$H1_ROOT/venv"
source "$H1_ROOT/venv/bin/activate"
python -m pip install numpy==2.3.5 scipy==1.17.0 tokenizers==0.22.2 onnxruntime==1.32.0 pyarrow==27.0.0 transformers==4.57.6 pytest==9.2.0
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/TianhaoMa5/DenMark.git "$H1_ROOT/DenMark"
git -C "$H1_ROOT/DenMark" checkout 41f8a98138bc18ae453828107ff3ee11cc0d85b9
git clone https://github.com/declare-lab/SemField.git "$H1_ROOT/SemField"
git -C "$H1_ROOT/SemField" checkout de17d042a090178bb09769a24adef9551292e8bf
export PYTHONPATH="$PWD/src:$H1_ROOT/DenMark:$H1_ROOT/SemField"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

cd "$H1_ROOT"
python "$H1_DIR/fetch.py" --data corpus --model model
python -m pytest -q "$H1_DIR/../../tests/test_semantic.py"
python "$H1_DIR/check_controls.py"
python "$H1_DIR/prepare.py" --data corpus --model model --cache cache pilot
python "$H1_DIR/pilot.py" --cache cache --output pilot.json
python "$H1_DIR/geometry.py" --cache cache --output results pilot
python "$H1_DIR/natural.py" --data corpus --model model --cache cache --output results/natural.json
python "$H1_DIR/timing.py" --data corpus --model model --cache cache --output results/timing.json
```

После пилотов вторая часть воспроизводит независимую оценку и требует больше процессорного времени. На время запуска влияют нагрузки других процессов и поколение процессора.

```bash
python "$H1_DIR/prepare.py" --data corpus --model model --cache cache multi30k paws
python "$H1_DIR/evaluate.py" --cache cache --output results multi30k
python "$H1_DIR/evaluate.py" --cache cache --output results paws
python "$H1_DIR/geometry.py" --cache cache --output results multi30k
python "$H1_DIR/describe_data.py" --data corpus --cache cache --model model --output results/input_audit.json
python "$H1_DIR/check_results.py" --data corpus --results results multi30k paws
```

### Контрольные точки

- [MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) — ONNX quint8 AVX2, 384 координаты, максимум 128 токенов. Среднее по всем токенам, включая специальные, без дополнения до общей длины, затем нормировка. Динамическая квантизация может менять результат при смене соседей по батчу, поэтому одна строка кодируется за один вызов.
- [Multi30K](https://aclanthology.org/W16-3210/) и [французский перевод](https://aclanthology.org/W17-4718/) — 1014 пилотных строк и 28 929 из 29 000 строк train после проверки выравнивания двух задач и удаления повторов. Все подписи одного изображения остаются в одном разделе. Вторая английская подпись другого автора — стресс-тест смены акцента и части фактов.
- [PAWS-X](https://aclanthology.org/D19-1382/) — 14 325 из 21 829 английских положительных примеров train. Исключаются повторное использование любой из двух строк и совпадения после нормировки. Малоизменённые пары не характеризуют глубокую переработку абзаца.
- [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) и [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) — только отрицательные примеры H1d с фактическим порядком. Содержимое исходных наборов в репозитории не дублируется. При использовании учитывайте условия их правообладателей.
- [Сравнения](controls.py) напрямую импортируют гиперплоскости, маски допустимых переходов, вычисление LSH и правило первого допустимого кандидата SemStamp из [адаптации DenMark](https://github.com/TianhaoMa5/DenMark/blob/41f8a98138bc18ae453828107ff3ee11cc0d85b9/denmark/baselines/semstamp/model.py). CUDA-генератор случайных чисел исходного SemStamp отличен от CPU. Заранее полученный набор фраз исключает повторную генерацию. Отдельный более сильный контроль динамически максимизирует число допустимых переходов. Тест SemField с равным весом строк из [первичного кода](https://github.com/declare-lab/SemField/blob/de17d042a090178bb09769a24adef9551292e8bf/semfield/semfield.py) должен остаться неизменным при перестановке, что проверяется программно. Это контроль инвариантности, по нему нельзя судить об эффективности исходного генератора.
- У [реализации H1](../../src/wassermark/semantic.py) ограничение порядка и сравнение с исходным текстом разделены. Детектор работает без эталона. В эксперименте соответствия источников используются только при формировании переводов, удалений и парных сравнений.

### Поля отчёта

В CSV одна строка задаёт метод, seed, длину и условие. Политика `empirical` означает отдельную калибровку по так же преобразованным отрицательным спискам. При `frozen_en` применяется порог оригинальных английских списков. При `analytic` используется заранее выведенный закон для случайного ключа. Метка `naive` относится к применению того же распределения инверсий к сырой проекции без гарантии для произвольного входа. Пропущенная эмпирическая строка уровня 0,1% означает недостаточную калибровочную выборку. Заголовок `threshold_gt` указывает строгий порог «больше», при аналитическом тесте сравнение идёт с p ≤ α. Значения `fp` и `tp` используют одинаковый знаменатель `n_test`. Доверительные границы Clopper–Pearson трактуются условно на фиксированной калибровке и предположении независимости списков.

Условие `alt` обозначает иную английскую подпись. `drop_de` — удаление четверти пунктов по исходным идентификаторам и перевод уцелевших на немецкий. `shuffle` — полное случайное перемешивание. Метод `assign` обозначает назначение на независимые позиции с центрированной оценкой, `trend` — линейный контраст, `first` и `optimal` — два способа применения переходов SemStamp. `field` — исходная статистика SemField. Угол и потребление времени в H1c оцениваются отдельно.
