"""Optional S214 transport on the local two-field editor; no persisted text."""

import asyncio
from functools import lru_cache
import json
import re
import threading
from time import monotonic

from fastapi import Request
from fastapi.responses import StreamingResponse
from wassermark.meaning_app import response
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import words
from .graph import Multi
from .live import load, choices, receive, hide, prefetch
from research.density221.code import deliver, read
from research.density221.demo import produce
from research.checked222.transport import recover, transmit


def process(
    editor, model, tokenizer, text, message, stop, stage, protocol="orbit", workers=4
):
    # All caches belong to this request. A later receipt starts from scratch.
    deadline = monotonic() + 870
    raw = load(model, tokenizer, workers)
    calls = 0
    gate = threading.Lock()

    @lru_cache(maxsize=16384)
    def forward(s):
        nonlocal calls
        if stop.is_set() or monotonic() > deadline:
            raise TimeoutError
        with gate:
            calls += 1
            if calls > 1600:
                raise TimeoutError
            stage[0] = (
                f"Проверяю варианты фраз в ruT5. Выполнено проходов модели — {calls - 1}."
            )
        return raw(s)

    wide = protocol == "orbit16"
    repair = protocol == "orbitfix"
    reader = Multi(forward, 9, "cycle")
    if message is None:
        prefetch([x for _, x in sentences(text)], forward, workers, 9)
        if repair:
            result = recover(text, forward)
        elif wide:
            result = read(text, reader, 16)
        else:
            result = receive(text, reader, 8, 8)
        if result is None:
            return response("Проверка ruT5 не прошла. Сообщение не найдено.")
        return response(
            ("Получены два байта" if wide else "Получен один байт")
            + " в HEX. Возможны случайные совпадения.",
            True,
            message=f"{result:04x}" if wide else f"{result:02x}",
        )
    changes = []
    if wide or repair:
        doc = produce(editor, text, forward, workers)
        if repair:
            posted, trace = transmit(doc, forward, int(message, 16))
        else:
            posted, trace = deliver(doc, reader, 16, int(message, 16))
        changes = trace.get("changes", [])
    else:
        doc = choices(editor, text, forward, workers)
        posted, trace = hide(doc, reader, int(message, 16), 8, 8, changes=changes)
    if posted is None:
        if trace.get("blocked"):
            return response(
                "Есть фразы, у которых после пересказа меняются код или границы. Запись отменена."
            )
        return response(
            "Сообщение с проверкой не поместилось. Нужно больше независимых формулировок."
        )
    detail = "Запись проверена для этой версии ruT5. Прочитайте изменения. Для извлечения выберите тот же формат."
    if repair:
        detail += " Допускается удаление одной фразы при сохранении границ остальных."
    if not changes:
        detail = "В тексте уже читается заданное сообщение. Изменений нет. Возможно случайное совпадение."
    return response(
        detail,
        True,
        text=posted,
        changes=changes,
        canKeep=False,
        short=False,
        protected=False,
    )


def install(app, lock, editor, model, tokenizer):
    def work(text, message, stop, stage, protocol):
        if not lock.acquire(False):
            return response("Редактор занят другим текстом. Повторите попытку позже.")
        try:
            return process(
                editor, model, tokenizer, text, message, stop, stage, protocol
            )
        except TimeoutError:
            return response(
                "Слишком много проходов модели. Попробуйте более короткую статью."
            )
        except Exception:
            return response(
                "Не удалось выполнить обработку ruT5. Текст сохранён без изменений."
            )
        finally:
            lock.release()

    async def stream(text, message, protocol):
        stage = ["Готовлю локальную модель. Обработка может занять несколько минут…"]
        stop = threading.Event()
        task = asyncio.create_task(
            asyncio.to_thread(work, text, message, stop, stage, protocol)
        )
        try:
            while not task.done():
                yield (
                    json.dumps(dict(pending=stage[0]), ensure_ascii=False) + "\n"
                ).encode()
                await asyncio.wait((task,), timeout=2.0)
            yield task.result().body + b"\n"
        finally:
            stop.set()

    @app.post("/api/orbit")
    async def operation(request: Request):
        try:
            data = json.loads(await request.body())
            if not isinstance(data, dict):
                raise ValueError
            protocol = data.pop("protocol", "orbit")
            if protocol not in ("orbit", "orbit16", "orbitfix"):
                raise ValueError
            if set(data) not in (
                {"text", "message"},
                {"text"},
            ):
                raise ValueError
            if not all(type(v) is str for v in data.values()):
                raise ValueError
            text = data["text"]
            text.encode("utf8")
            message = data.get("message")
            digits = 4 if protocol == "orbit16" else 2
            if message is not None and not re.fullmatch(
                f"[0-9a-fA-F]{{{digits}}}", message
            ):
                return response(f"Укажите ровно {digits} шестнадцатеричные цифры.")
        except (ValueError, TypeError, RecursionError):
            return response("Проверьте содержимое полей.", status=400)
        if len(text) > 40000 or len(words(text)) > 2000:
            return response(
                "Экспериментальный режим рассчитан на текст до 2 000 слов и 40 000 знаков."
            )
        if not words(text) or (message is not None and len(words(text)) < 8):
            return response("Слишком короткий текст для режима ruT5.")
        if request.headers.get("accept") == "application/x-ndjson":
            return StreamingResponse(
                stream(text, message, protocol),
                media_type="application/x-ndjson",
                headers={"X-Accel-Buffering": "no"},
            )
        return await asyncio.to_thread(
            work, text, message, threading.Event(), [""], protocol
        )
