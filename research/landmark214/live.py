"""One-shot CPU writer / channel / blind reader. No persisted graph or lookup table."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
from time import perf_counter
import sys
from research.stress198.generate import Transform
from research.mixtures212.generate import pool
from research.mixtures212.probe import project, materialize
from .graph import Multi, separated, available
from .check import restrict, exact
from wassermark.meaning_editor import Editor, sentences
from wassermark.meaning_native import propose, prepare, preserve_speech, safe_bank


def load(models, tokenizer):
    engine = Transform("rut5", models, tokenizer)
    file = Path(__file__).parent.parent / "stress198/models.json"
    if engine.files != json.loads(file.read_bytes())["models"]["rut5"]["files"]:
        raise ValueError("This experiment requires the frozen S198 ruT5 weights.")
    return lru_cache(maxsize=16384)(engine.__call__)


def choices(editor, t, F):
    raw = propose(editor, t)
    bank = preserve_speech(
        t, safe_bank(t, prepare(t, [e for src in raw.values() for e in src]))
    )
    items = pool(t, bank)
    for row in items:
        for v in row["values"]:
            v["after"] = F(" ".join(v["text"].split()))
    return dict(text=t, rows=items)


def transform(t, F, mode):
    from random import Random

    rng = Random(214)
    out = []
    prev = 0
    for i, (a, s) in enumerate(sentences(t)):
        out.append(t[prev:a])
        out.append(F(" ".join(s.split())) if mode == "all" or rng.getrandbits(1) else s)
        prev = a + len(s)
    return "".join(out) + t[prev:]


def receive(text, reader, bits, guard):
    result = reader.read(text)
    if result is None or result % (1 << guard):
        return None
    return (result >> guard) % (1 << bits)


def hide(doc, reader, payload, bits, guard):
    width = bits + guard
    groups = available(doc, reader)
    groups = restrict(
        doc, [[v for v in g if not v.drift] for g in project(groups, width)]
    )
    if not all(groups):
        return None, dict(blocked=sum(not g for g in groups))
    count, back = exact(groups, width)
    found = back(payload << guard)
    if not found or not separated(doc, found):
        return None, dict(reached=count)
    for mask in (0, -1):
        t = materialize(doc, found, mask)
        if receive(t, reader, bits, guard) != payload:
            return None, dict(reached=count, failed=True)
    return materialize(doc, found, 0), dict(
        reached=count, edits=sum(v.j > 0 for v in found)
    )


def run(action, text, model, tokenizer, format, editor=None, message=None):
    k, h = {"checked": (8, 8), "raw8": (8, 0), "raw16": (16, 0)}[format]
    start = perf_counter()
    s = text.read_text(encoding="utf-8-sig")
    if len(s) > 40000 or not s.strip():
        raise ValueError("Use nonempty documents of at most 40000 characters.")
    F = load(model, tokenizer)
    reader = Multi(F, 9, "cycle")
    log = {}
    if action == "reveal":
        num = receive(s, reader, k, h)
        out = None if num is None else format_hex(num, k)
    elif action == "write":
        if (
            not editor
            or not message
            or not re.fullmatch("[a-fA-F0-9]{" + str(k // 4) + "}", message)
        ):
            raise ValueError(
                "Select the editor and provide the correct number of hex characters."
            )
        doc = choices(Editor(editor, threads=1), s, F)
        out, log = hide(doc, reader, int(message, 16), k, h)
    else:
        out = transform(s, F, action)
    log.update(
        phase=action,
        calls=F.cache_info().misses,
        seconds=round(perf_counter() - start, 3),
        success=out is not None,
    )
    print(json.dumps(log), file=sys.stderr)
    if out is None:
        sys.exit(2)
    sys.stdout.buffer.write(out.encode("utf-8"))
    if action == "reveal":
        print()


def format_hex(n, bits):
    return f"{n:0{bits // 4}x}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["write", "all", "mixed", "reveal"])
    p.add_argument("text", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--editor", type=Path)
    p.add_argument("--format", choices=("checked", "raw8", "raw16"), default="checked")
    p.add_argument("--message")
    run(**vars(p.parse_args()))
