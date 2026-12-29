"""Public classroom page examples and local, pixel-only transcription.

The page selection and bilingual reduction are independent of any key.
Submit exactly one prepared text to R10c. A refusal is final for that input.
OCR is optional and requires Pillow, Tesseract and the two study models.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import threading

from .live_mark import MarkError

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_TEXT = 24_000
OCR_TIMEOUT = 15
_BUSY = threading.BoundedSemaphore(1)
_LANG = {"auto": "rus+eng", "ru": "rus", "en": "eng",
         "rus+eng": "rus+eng", "rus": "rus", "eng": "eng"}
# tessdata_fast 4.1.0, frozen in research/paper10/audit.py.
_HASHES = {
    "rus": "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225",
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
}

# Complete visible lines from output/pdf/s30-lesson.pdf, via pdftotext -layout.
# Tests check both pages against the archived printout, including the prompts.
_PAGES = (
    """WASSERMARK Грамматика / Grammar 01 / 02
Что описывает прилагательное?
What does each adjective describe?
Выпишите две пары слов. В каждой паре нужны прилагательное и существительное.
Write down two pairs of words. Each pair should include an adjective and a noun.
РУССКИЙ
После бури рассеянный фермер нёс
лёгкую коробку мимо площадки.
ENGLISH
After the storm, a distracted farmer carried
a lightweight box past the playground.
Человек / Person
Предмет / Object
Замените второе прилагательное. Как изменился смысл?
Replace the second adjective. How has the meaning changed?
Для проверки метки скопируйте только текст внутри одной рамки.
To check the watermark, copy only the text inside one box.""",
    """WASSERMARK Сверка заказов / Checking orders 02 / 02
Кому отправить посылку?
Who should receive each parcel?
Сравните две версии одного задания. Все покупатели вымышлены.
Compare the two versions of this exercise. All the customers are fictional.
РУССКИЙ
Представим отдел выдачи заказов. Сергей из Саппоро заказывает парик. Ноа из
Осло выбирает салфетку. Бруно из Аммана хочет купить монитор. Мелани из
Баку покупает коврик. Сьюзан из Бухареста заказывает бумеранг. Клара из
Челябинска выбирает духовку. Себастьян из Бордо хочет купить рубашку.
Мишель из Могилёва покупает кактус. Чтобы не перепутать посылки,
проверяем по каждой записи, кто откуда и что выбрал. Одного совпадения
общего числа покупок недостаточно.
ENGLISH
Imagine a collection of orders at a shop. Sergey from Sapporo orders a wig. Noah
from Oslo chooses a napkin. Bruno from Amman wants to buy a monitor. Melanie
from Baku buys a rug. Susan from Bucharest orders a boomerang. Clara from
Chelyabinsk chooses an oven. Sebastian from Bordeaux wants to buy a shirt. Michelle
from Mogilev buys a cactus. To avoid a mix-up, check each customer's name and city
against the item ordered. Counting the parcels alone cannot tell you whether the
contents are right.
Откуда первый покупатель? Что выбрал последний?
Where is the first customer from? What did the last customer choose?
Как можно перепутать заказы, даже если число посылок верное?
How could the orders be mixed up even if the parcel count is correct?
Для проверки метки скопируйте только текст внутри одной рамки.
To check the watermark, copy only the text inside one box.""",
)


def page(index: int) -> str:
    """Full text of one public page before bilingual reduction."""
    if type(index) is not int or index not in (1, 2):
        raise MarkError("Выберите страницу 1 или 2.")
    return _PAGES[index - 1]


def prepare(text: str) -> str:
    """Run the same single public choice as research.paper10.ordered_page."""
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        raise MarkError("Нужен текст задания длиной до 24 000 символов.")
    try:
        from research.paper10 import ordered
    except ImportError as exc:
        raise MarkError("Для разбора страниц запустите студию из корня проекта.") from exc
    request = ordered.prepare(" ".join(text.split()), mode="order")
    if not request.text:
        raise MarkError("Версии задания противоречат друг другу или не позволяют однозначно выбрать текст.")
    return request.text


def _tools():
    program = shutil.which("tesseract")
    if not program:
        raise MarkError("Для локального распознавания нужен Tesseract.")
    configured = os.environ.get("WM_TESSDATA") or os.environ.get("TESSDATA_PREFIX")
    roots = ([Path(configured)] if configured else [
        Path(__file__).resolve().parents[3] / "scratch/semantic/paper10/tessdata",
        Path("/usr/share/tesseract-ocr/5/tessdata"),
    ])
    for root in roots:
        try:
            for name, digest in _HASHES.items():
                with (root / f"{name}.traineddata").open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        break
            else:
                return program, root
        except OSError:
            continue
    raise MarkError("Для распознавания нужны проверенные модели rus и eng в WM_TESSDATA.")


def ocr_available() -> bool:
    """Check optional local dependencies without calling an external service."""
    try:
        from PIL import Image, ImageOps  # noqa: F401
        _tools()
    except (ImportError, MarkError):
        return False
    return True


def _pixels(data: bytes) -> bytes:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise MarkError("Для чтения снимка требуется Pillow.") from exc
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as img:
            if img.width * img.height > MAX_PIXELS or max(img.size) > 10_000:
                raise MarkError("Допустимо до 12 мегапикселей и 10 000 пикселей на сторону.")
            if getattr(img, "n_frames", 1) != 1:
                raise MarkError("Нужен один кадр PNG или JPEG.")
            # Strip all metadata and use visible pixels on a white page.
            img = ImageOps.exif_transpose(img)
            if "A" in img.getbands() or "transparency" in img.info:
                rgba = img.convert("RGBA")
                gray = Image.new("L", img.size, 255)
                gray.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
            else:
                gray = img.convert("L")
            return f"P5\n{gray.width} {gray.height}\n255\n".encode() + gray.tobytes()
    except MarkError:
        raise
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise MarkError("Не удалось открыть снимок. Выберите исправный PNG или JPEG.") from exc


def ocr(data: bytes, lang: str = "rus+eng") -> str:
    """Return one uncorrected OCR transcript from memory. Call prepare separately."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise MarkError("Нужен снимок PNG или JPEG объёмом до 8 МиБ.")
    if not isinstance(lang, str) or lang not in _LANG:
        raise MarkError("Выберите русский, английский или оба языка.")
    if not _BUSY.acquire(blocking=False):
        raise MarkError("Другой снимок ещё распознаётся. Попробуйте чуть позже.")
    try:
        pixels = _pixels(data)
        program, models = _tools()
        cmd = [program, "stdin", "stdout", "--tessdata-dir", str(models),
               "-l", _LANG[lang], "--psm", "6", "--dpi", "150"]
        try:
            result = subprocess.run(
                cmd, input=pixels, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=OCR_TIMEOUT, check=True,
                env={"OMP_NUM_THREADS": "1", "OMP_THREAD_LIMIT": "1", "LC_ALL": "C.UTF-8"})
            text = result.stdout.decode("utf-8").strip()
        except subprocess.TimeoutExpired as exc:
            raise MarkError("Распознавание заняло больше 15 секунд. Уменьшите снимок.") from exc
        except (OSError, UnicodeError, subprocess.CalledProcessError) as exc:
            raise MarkError("Не удалось распознать снимок локально.") from exc
        if not text:
            raise MarkError("На снимке не удалось различить текст.")
        if len(text) > MAX_TEXT:
            raise MarkError("Распознано больше 24 000 символов. Оставьте одну страницу.")
        return text
    finally:
        _BUSY.release()
