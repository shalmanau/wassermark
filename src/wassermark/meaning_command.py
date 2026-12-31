"""Run a trusted local editor with the article alone, for the CLI and studio."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import math
import os
import signal

from . import meaning_bag, meaning_provider as provider
from .meaning_editor import upper_bound
from .meaning_frame import serialize
from .meaning_provider import InvalidInput, Refusal
from .meaning_short import supported
from .meaning_text import CannotWrite, Encoded, valid_message

WEB_TIMEOUT = 120.0


async def run_editor(command, request, timeout):
    """Bound both pipes concurrently. Only the operator supplies the command."""
    if not command or not math.isfinite(timeout) or timeout <= 0:
        raise InvalidInput("Укажите локальную команду и положительный таймаут в секундах.")
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SystemRoot") if k in os.environ}
    env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        proc = await asyncio.create_subprocess_exec(
            *command, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=os.name == "posix",
        )
    except (ValueError, OSError):
        raise InvalidInput("Не удалось запустить локального редактора. Проверьте путь и права.") from None
    done = False
    try:
        async with asyncio.timeout(timeout):
            proc.stdin.write(request.encode("utf-8"))
            proc.stdin.close()
            data = bytearray()
            while part := await proc.stdout.read(65536):
                data.extend(part)
                if len(data) > provider.MAX_RESPONSE:
                    raise InvalidInput("Ответ редактора больше 1 МиБ.")
            if await proc.wait():
                raise InvalidInput("Локальный редактор завершился с ошибкой.")
            done = True
            return bytes(data)
    except TimeoutError:
        raise InvalidInput("Истекло время ожидания ответа редактора.") from None
    finally:
        if not done:
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            # Resume the transport if an oversized response paused it.
            with suppress(TimeoutError):
                async with asyncio.timeout(1):
                    while await proc.stdout.read(65536):
                        pass
                    await proc.wait()


def _write(choices: provider.Proposals, message: str, *, short: bool) -> Encoded:
    """Prefer protection when the bank is large enough, without requiring bchlib."""
    # Several rewrites starting at the same position are alternatives. The
    # individual codec will also discount other overlaps and ineffective edits.
    room = upper_bound(choices.edits)
    size = serialize(message)[1] + meaning_bag.TRAIL
    codecs = meaning_bag.codecs()
    for budget in range(len(codecs), 0, -1):
        codec = codecs[budget - 1]
        if size > 8 * codec.k or room < size + codec.check:
            continue
        try:
            return choices.write(message, protect_words=budget)
        except Refusal:
            continue
    return choices.write(message, short=short)


def _check_message(message, short):
    if not valid_message(message):
        raise CannotWrite("Нужно непустое сообщение до 96 байт UTF-8 без управляющих символов.")
    if type(short) is not bool or (short and not supported(message)):
        raise CannotWrite("Для этого режима введите одну русскую или латинскую букву либо цифру.")


def write_from_proposals(text: str, message: str, raw: bytes, *, short=False, progress=None) -> Encoded:
    """Validate an untrusted UTF-8 response and select only verified edits."""
    _check_message(message, short)
    if progress:
        progress("Проверяю предложенные формулировки…")
    try:
        choices = provider.proposals(text, raw)
        if not choices.edits:
            if choices.total:
                raise CannotWrite("Ни одна из предложенных правок не прошла проверку.")
            raise CannotWrite("Редактор не предложил правок.")
        if progress:
            progress("Подбираю сочетание правок и проверяю чтение…")
        return _write(choices, message, short=short)
    except (InvalidInput, Refusal) as exc:
        # Only these exceptions contain public diagnostics. The app handles
        # unexpected errors without exposing any of their text.
        raise CannotWrite(str(exc)) from None


class CommandEditor:
    """Synchronous studio writer. The server calls hide in a worker thread."""

    def __init__(self, command, *, timeout=WEB_TIMEOUT):
        if not command or isinstance(command, (str, bytes)) or not command[0]:
            raise InvalidInput("Укажите программу после --editor-command.")
        if not 0 < timeout <= WEB_TIMEOUT:
            raise InvalidInput("Таймаут редактора должен быть больше нуля и не больше 120 секунд.")
        self.command = tuple(command)
        self.timeout = timeout

    async def _reply(self, request, progress):
        if progress is None:
            return await run_editor(self.command, request, self.timeout)
        # The stream callback also checks whether the client disconnected.
        # A silent editor must not keep the studio locked until its timeout.
        stage = "Жду вариантов от локального редактора…"
        progress(stage)
        task = asyncio.create_task(run_editor(self.command, request, self.timeout))
        try:
            while not task.done():
                done, _ = await asyncio.wait((task,), timeout=1)
                if not done:
                    progress(stage)
            return task.result()
        finally:
            if task.cancel():
                with suppress(asyncio.CancelledError):
                    await task

    def hide(self, text: str, message: str, *, short=False, progress=None) -> Encoded:
        _check_message(message, short)
        try:
            request = provider.prompt(text)
            raw = asyncio.run(self._reply(request, progress))
        except InvalidInput as exc:
            raise CannotWrite(str(exc)) from None
        return write_from_proposals(text, message, raw, short=short, progress=progress)
