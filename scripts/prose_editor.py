"""Локальный редактор S127. Запрос, запись с проверкой и слепое чтение."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import math
import os
import signal
import sys

from wassermark import meaning_provider as provider
from wassermark.meaning_frame import MAX_BYTES
from wassermark.meaning_provider import InvalidInput, Refusal


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally repeats unrecognized arguments, including their values.
        self.print_usage(sys.stderr)
        self.exit(2, "Проверьте параметры в --help. Сообщение передавайте только через --message-file.\n")


async def run_editor(command, request, timeout):
    """Bound both pipes concurrently. The command comes solely from the CLI."""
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


def _input(path, limit, label):
    try:
        if path == "-":
            data = sys.stdin.buffer.read(limit+1)
        else:
            with open(path, "rb") as stream:
                data = stream.read(limit+1)
    except OSError:
        raise InvalidInput(f"Не удалось прочитать {label}.") from None
    if len(data) > limit:
        raise InvalidInput(f"Слишком большой ввод ({label}). Допускается до {limit} байт.")
    return data


def _output(path, value):
    data = value.encode("utf-8")
    if path == "-":
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    else:
        with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            stream.write(data)


def _write(args, text):
    if args.command is not None:
        raw = asyncio.run(run_editor(args.command, provider.prompt(text), args.timeout))
    else:
        raw = _input(args.proposals, provider.MAX_RESPONSE, "ответ редактора")
    choices = provider.proposals(text, raw)
    if not choices.edits:
        if choices.total:
            raise Refusal("Все правки отклонены. Проверьте поля, точные вхождения и границы слов.")
        raise Refusal("Редактор не предложил правок.")
    positions = len({(e.start, e.end) for e in choices.edits})
    print(f"Допущено правок {len(choices.edits)} из {choices.total}, участков {positions}.", file=sys.stderr)
    # Do not open the message until the independent proposals are fixed.
    message = _input(args.message_file, MAX_BYTES, "сообщение").decode("utf-8")
    packet = choices.write(message, protect_words=args.protect_words)
    return packet.text, f"Запись проверена. Использовано правок {len(packet.edits)}. Перечитайте текст."


def _arguments():
    parser = _Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (("prompt", "запрос к редактору"), ("write", "запись по правкам"),
                            ("read", "чтение готового текста")):
        sub = modes.add_parser(mode, help=help_text, allow_abbrev=False)
        sub.add_argument("source", help="файл текста в UTF-8 или - для stdin")
        sub.add_argument("-o", "--output", default="-", help="новый файл результата (по умолчанию stdout)")
        if mode == "write":
            sub.add_argument("--message-file", required=True, help="файл сообщения в UTF-8 или - для stdin")
            sub.add_argument("--protect-words", type=int, choices=(1, 2, 3), default=0,
                             help="требовать исправления 1–3 замен слов, нужен bchlib 2.1.3")
            sub.add_argument("--timeout", type=float, default=180, help="секунды на ответ редактора (180)")
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--proposals", help="JSON-ответ редактора или - для stdin")
            group.add_argument("--command", nargs=argparse.REMAINDER, help="программа и её аргументы до конца строки")
    return parser.parse_args()


def _check_inputs(args):
    def info(path):
        return os.fstat(sys.stdin.fileno()) if path == "-" else os.stat(path)

    if (args.source, args.message_file, args.proposals).count("-") > 1:
        raise InvalidInput("Только один из входных файлов может быть stdin.")
    message = info(args.message_file)
    if any(os.path.samestat(info(path), message) for path in (args.source, args.proposals) if path):
        raise InvalidInput("Для сообщения нужен отдельный файл.")


def main():
    args = _arguments()
    try:
        if args.output != "-" and os.path.lexists(args.output):
            raise InvalidInput("Выходной файл уже существует. Выберите новое имя.")
        if args.mode == "write":
            _check_inputs(args)
        text = _input(args.source, 4*provider.MAX_CHARS, "документ").decode("utf-8")
        if args.mode == "prompt":
            value, report = provider.prompt(text), ""
        elif args.mode == "write":
            value, report = _write(args, text)
        else:
            result = provider.read(text)
            value = result.message
            detail = "Чтение с исправлением ошибки." if result.corrected else "Сообщение прочитано."
            report = f"{detail} Профиль {result.method}."
        _output(args.output, value)
        if report:
            print(report, file=sys.stderr)
        return 0
    except Refusal as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except InvalidInput as exc:
        print(str(exc), file=sys.stderr)
    except UnicodeError:
        print("Проверьте кодировку UTF-8.", file=sys.stderr)
    except OSError:
        print("Не удалось открыть, прочитать или записать файл. Проверьте пути и права.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
