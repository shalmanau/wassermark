"""Generate one ordinary answer, or read a message from text on stdin or disk."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import sys
import time

import numpy as np

from .prose_generate import ProseWriter, answer, load_model, vocabulary
from .prose_payload import ProsePayload


def create_key(path):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(secrets.token_bytes(32))


def material(args):
    if args.key_file is None:
        return np.random.default_rng([8, args.demo_key]).bytes(32)
    if args.key_file.stat().st_mode & 0o077:
        raise PermissionError("Keep the key private (chmod 600)")
    key = args.key_file.read_bytes()
    if len(key) != 32:
        raise ValueError("Expected a file of 32 random bytes")
    return key


def payload(args):
    if args.message is not None:
        if args.bits is not None:
            raise ValueError("The number of bytes follows from the UTF-8 message")
        data = args.message.encode()
        if len(data) not in (1, 2) or not args.message.isprintable():
            raise ValueError("This open-prose profile accepts 1 or 2 printable UTF-8 bytes")
        return len(data) * 8, int.from_bytes(data, "big")
    if args.value is None:
        if args.bits is not None:
            raise ValueError("Give --value together with --bits")
        return 0, None
    bits = args.bits if args.bits is not None else (8 if args.value < 256 else 16)
    if not 0 <= args.value < 1 << bits:
        raise ValueError("Value outside the selected range")
    return bits, args.value


def result_dict(result):
    info = asdict(result)
    if result.detected and result.value is not None:
        raw = result.value.to_bytes(result.bits // 8, "big")
        info["hex"] = raw.hex()
        try:
            text = raw.decode("utf8")
        except UnicodeDecodeError:
            pass
        else:
            if text.isprintable():
                info["as_utf8"] = text
    return info


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    gen = commands.add_parser("keygen", help="Create a new private key without overwriting")
    gen.add_argument("path", type=Path)
    read = commands.add_parser("read", help="Read a text without loading any weights")
    write = commands.add_parser("write", help="Print one answer. Print verification on stderr")
    for mode in read, write:
        mode.add_argument("--alpha", type=float, default=.001, choices=(.001, .01))
        group = mode.add_mutually_exclusive_group(required=True)
        group.add_argument("--key-file", type=Path)
        group.add_argument("--demo-key", type=int, help="Public integer seed, not a secret")
    read.add_argument("--tokenizer", type=Path, required=True, help="Qwen3-0.6B/tokenizer.json")
    read.add_argument("file", type=Path, nargs="?", help="UTF-8 text. Omit to use stdin")
    write.add_argument("--models", type=Path, required=True)
    write.add_argument("--model", default="ar4", choices=("ar", "ar4", "fast"))
    write.add_argument("--threads", type=int, default=2)
    write.add_argument("--seed", type=int, help="Sampling seed. Omit for a fresh draw")
    write.add_argument("--bits", type=int, choices=(8, 16))
    settings = write.add_mutually_exclusive_group()
    settings.add_argument("--value", type=int, help="Integer 0..65535. Omit for presence alone")
    settings.add_argument("--message", help="1 or 2 bytes of printable UTF-8")
    settings.add_argument("--plain", action="store_true", help="Unmarked control")
    write.add_argument("prompt")
    return p


def main(argv=None):
    p = cli()
    args = p.parse_args(argv)
    try:
        if args.action == "keygen":
            create_key(args.path)
            return
        key = material(args)
        if args.action == "read":
            text = sys.stdin.read() if args.file is None else args.file.read_text(encoding="utf-8")
            reader = ProsePayload(vocabulary(args.tokenizer), key)
            tic = time.perf_counter()
            result = reader.detect(text, alpha=args.alpha)
            info = result_dict(result)
            info["read_ms"] = round((time.perf_counter()-tic)*1000, 3)
            print(json.dumps(info, ensure_ascii=False))
            return
        bits, value = payload(args)
        if args.threads < 1 or not args.prompt.strip():
            raise ValueError("Positive thread count and non-empty prompt required")
        tok = vocabulary(args.models / "Qwen3-0.6B/tokenizer.json")
        writer = ProseWriter(tok, key, bits=bits, value=value, plain=args.plain)
        seed = args.seed if args.seed is not None else secrets.randbits(32)
        model = load_model(args.models, args.model, threads=args.threads)
        text, meta = answer(model, args.model, writer, [{"role":"user","content":args.prompt}],
                            seed=seed)
        result = ProsePayload(tok, key).detect(text, alpha=args.alpha)
        confirmed = (result.detected and not args.plain and
                     (result.bits, result.value) == (bits, value))
        check = {"requested": "plain" if args.plain else ("payload" if bits else "presence"),
                 "confirmed": confirmed, "stage": meta["stage"], "seconds": meta["seconds"],
                 "readback": result_dict(result)}
        print(json.dumps(check, ensure_ascii=False), file=sys.stderr)
        print(text)
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
