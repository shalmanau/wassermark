"""Small standard-library client for the published text-only reading protocol."""

import argparse
import sys
from pathlib import Path

from wassermark.meaning_protocol import Conflict, read
from wassermark.meaning_burst import receive as recover
from wassermark.meaning_ladder import read16


def main():
    parser = argparse.ArgumentParser(
        description="Прочитать сообщение из связного текста Wassermark."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Файл UTF-8. Если не задан, текст читается из stdin.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--bag16",
        action="store_true",
        help="16 бит в HEX с произвольным порядком фраз.",
    )
    mode.add_argument(
        "--legacy", action="store_true", help="Прежние проверки форматов A и B."
    )
    args = parser.parse_args()
    try:
        text = (
            args.file.read_bytes() if args.file else sys.stdin.buffer.read()
        ).decode("utf-8-sig")
    except (OSError, ValueError):
        sys.exit("Не удалось открыть текст. Проверьте путь к файлу и кодировку UTF-8.")
    if not text.strip() or len(text) > 140000:
        sys.exit("Для чтения требуется текст длиной от 1 до 140 000 знаков.")
    reply = (read16 if args.bag16 else read if args.legacy else recover)(text)
    if isinstance(reply, Conflict):
        sys.exit("Обнаружены разные сообщения. Достоверного чтения нет.")
    if not reply or reply.tentative:
        sys.exit("Подтверждённое сообщение не найдено.")
    if sys.stdout.isatty():
        print(reply.message)
    else:
        sys.stdout.buffer.write(reply.message.encode("utf-8") + b"\n")


if __name__ == "__main__":
    main()
