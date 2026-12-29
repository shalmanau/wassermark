"""Stateless bilingual order examples for the live studio.

The public routing test never examines a key. The only persisted state is
the studio's R10c key. Payloads are bytes, including any leading zero bytes.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import tempfile

from .entities import normalize
from .event_code import full_plan, shape
from .event_extra import extract
from .event_text import EventText
from .exercise_reader import ExerciseKey
from .live_mark import MarkError

_LEVEL = .001
_LIMIT = 24_000
_KEY_FILE = "studio-r10c-v1.wmkey"
_WORD = re.compile(r"[^\W\d_]+")
# Distinct words of the two fixed frames in event_text.render. A single
# word edit can remove at most one. Orders in the spreadsheet story share
# some vocabulary but neither frame.
_FRAMES = (
    frozenset("отдел выдачи заказов перепутать посылки покупок".split()),
    frozenset("collection orders shop customer item ordered parcels contents".split()),
)


def _read_key(path: Path) -> ExerciseKey:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                or info.st_uid != os.geteuid()):
            raise PermissionError("Ключ студии должен быть закрытым файлом владельца (0600).")
        return ExerciseKey.from_bytes(stream.read())


def load_studio_key(private_dir) -> ExerciseKey:
    """Create once, publish atomically and fail closed on invalid saved keys."""
    directory = Path(private_dir)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / _KEY_FILE
    try:
        return _read_key(path)
    except FileNotFoundError:
        pass

    # A racing worker can only observe a fully written file. A hard link
    # publishes without replacing the winning key, even across processes.
    fd, pending = tempfile.mkstemp(dir=directory, prefix=".studio-", suffix=".wmkey")
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(fd, 0o600)
            stream.write(ExerciseKey.fresh().to_bytes())
            stream.flush()
            os.fsync(fd)
        try:
            os.link(pending, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(pending)
    return _read_key(path)


def pack_payload(format, value, *, max_bits=64) -> bytes | None:
    """Validate without trimming or converting text via a JavaScript number."""
    if type(max_bits) is not int or max_bits not in (8, 16, 64):
        raise MarkError("Выберите режим на 8, 16 или 64 бита.")
    if not isinstance(value, str) or not isinstance(format, str):
        raise MarkError("Формат и сообщение должны быть строками.")
    if len(value) > _LIMIT:
        raise MarkError("Слишком длинное сообщение.")
    size = max_bits // 8
    if format == "only":
        if value:
            raise MarkError("Для метки без сообщения оставьте поле пустым.")
        return None
    if format == "utf8":
        if not value or not value.isprintable():
            raise MarkError("Введите печатный текст без переводов строк и управляющих символов.")
        raw = value.encode("utf-8")
        if len(raw) > size:
            raise MarkError(f"Длина в байтах UTF-8 — {len(raw)}. Максимум для этого режима — {size}.")
        return raw
    if format == "decimal":
        largest = str((1 << max_bits) - 1)
        digits = value.lstrip("0") or "0"
        if (not re.fullmatch(r"[0-9]+", value)
                or (len(digits), digits) > (len(largest), largest)):
            raise MarkError(f"Введите целое число от 0 до {largest} только цифрами от 0 до 9.")
        return int(digits).to_bytes(size, "big")
    if format == "hex":
        if not (2 <= len(value) <= 2 * size and len(value) % 2 == 0
                and re.fullmatch(r"[0-9a-fA-F]+", value)):
            raise MarkError(f"Нужны пары цифр 0–9 или букв A–F без пробелов. Максимум пар — {size}.")
        return bytes.fromhex(value)
    if format == "binary":
        if not (8 <= len(value) <= max_bits and len(value) % 8 == 0
                and re.fullmatch(r"[01]+", value)):
            raise MarkError(f"Введите нули и единицы без пробелов. Длина кратна 8, максимум — {max_bits} бит.")
        return int(value, 2).to_bytes(len(value) // 8, "big")
    raise MarkError("Выберите один из доступных форматов сообщения.")


def payload_fields(raw: bytes | None) -> dict:
    """JSON-safe rendering that distinguishes no message from any width of zero."""
    if raw is None:
        return dict(bits=0, decimal=None, hex=None, utf8=None)
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= 8:
        raise MarkError("Сообщение должно содержать от 1 до 8 байтов.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    return dict(bits=8 * len(raw), decimal=str(int.from_bytes(raw, "big")), hex=raw.hex(),
                utf8=text if text and text.isprintable() else None)


def _check_text(text):
    if not isinstance(text, str) or len(text) > _LIMIT:
        raise MarkError("Нужен текст длиной до 24 000 символов.")


class EventChannel:
    """S26b ordered roles, unordered events, under the private R10c key."""

    def __init__(self, private_dir):
        self.key = load_studio_key(private_dir)
        self._events = EventText(self.key.events, version="insert")

    @staticmethod
    def matches(text) -> bool:
        """Conservative auto route. Explicit reading also accepts unframed data."""
        _check_text(text)
        terms = set(_WORD.findall(normalize(text)))
        if not any(len(frame - terms) <= 1 for frame in _FRAMES):
            return False
        _, _, price = full_plan(*shape(extract(text)), version="insert")
        return 0 < price <= _LEVEL

    def detect(self, text) -> dict:
        _check_text(text)
        rows = extract(text)
        hit = self._events.read(rows, alpha=_LEVEL)
        # hit.observed counts fields, while the UI reports extracted rows.
        return dict(channel="events", detected=hit.detected, p=hit.p,
                    count=len(rows), nominal=_LEVEL, **payload_fields(hit.data))

    def create(self, format, value, lang) -> dict:
        if lang not in ("ru", "en"):
            raise MarkError("Выберите русский или английский язык.")
        raw = pack_payload(format, value)
        text = self._events.write(raw, lang=lang)
        result = self.detect(text)
        if (not result["detected"] or result["bits"] != 8 * len(raw or b"")
                or result["hex"] != (raw.hex() if raw is not None else None)):
            raise MarkError("Проверка готового текста не подтвердила метку и данные.")
        return dict(text=text, **result)
