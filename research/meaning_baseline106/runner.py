"""S106-U, unmodified upstream MaskedStego on a fixed Russian corpus."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from difflib import SequenceMatcher
from hashlib import file_digest, sha256
from importlib.metadata import version
import io
import json
from pathlib import Path
import re
import resource
import sys
import time

from research.meaning_prior.ueoka import PARAMS, SOURCE_SHA, STOP_SHA, upstream
from wassermark.meaning_text import WORD_RE, words

HERE = Path(__file__).parent
PLAN_SHA = "6fabe0d83c35fb3b198787f8d5627e6c3e1e5e53ef7d435ef214f31a124896a2"
MODEL_SHA = {
    "config.json": "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
    "tokenizer_config.json": "74aab51b71a8d116c035464df96c600770f9844696b8965e397b2b1649010686",
    "vocab.txt": "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0",
}
SPLITS = ("test", "testlong")
MESSAGES = ("hu", "я", "да", "Река", "6wYqT2Zp")
ALIGNED = ("Сова", "036cf7c6aea61b1f")
BLOCK = 32
LIMIT = 256
ERRORS = (ValueError, RuntimeError, IndexError, OverflowError)


def digest(s):
    return sha256(s.encode()).hexdigest()


def verify(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Different file {path.name}")


def documents(directory):
    for split in SPLITS:
        reference = json.loads((HERE.parent / "meaning_studio" / f"{split}.json").read_bytes())
        rows = json.loads((directory / f"{split}.json").read_bytes())
        if len(rows) != (12 if split == "test" else 6):
            raise ValueError("Wrong number of articles")
        for meta, row in zip(reference, rows, strict=True):
            if (meta["id"] != row["id"] or digest(row["text"]) != meta["sha256"]
                    or len(words(row["text"])) != meta["words"]):
                raise ValueError("Different source article")
            yield split, meta, row["text"]


def _bounds(text, tokenizer, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    if start == end:
        return
    size = len(tokenizer.encode(text[start:end], truncation=False))
    if size <= LIMIT:
        yield start, end, size
        return
    at = [m.start() for m in WORD_RE.finditer(text, start, end)]
    if len(at) < 2:
        raise ValueError("Single word exceeds limit")
    mid = at[len(at)//2]
    yield from _bounds(text, tokenizer, start, mid)
    yield from _bounds(text, tokenizer, mid, end)


def segments(text, tokenizer):
    """Offsets depend only on this text. Empty lines stay in the gaps."""
    for line in re.finditer(r"[^\r\n]+", text):
        starts = [m.start() for m in WORD_RE.finditer(text, line.start(), line.end())]
        edges = [line.start(), *starts[BLOCK::BLOCK], line.end()]
        for start, end in zip(edges, edges[1:]):
            yield from _bounds(text, tokenizer, start, end)


def typography(original, raw):
    """Preserve spacing only where the sequence of non-space separators agrees."""
    chunks = re.split(r"([^\W_]+)", original)
    out = re.split(r"([^\W_]+)", raw)
    if len(chunks) != len(out):
        return raw
    for a, b in zip(chunks[::2], out[::2], strict=True):
        if "".join(a.split()) != "".join(b.split()):
            return raw
    chunks[1::2] = out[1::2]
    return "".join(chunks)


def binary(message):
    return "".join(f"{b:08b}" for b in message.encode("utf8"))


def write(model, source, bits, full=False):
    """Process a prefix up to capacity or every block, without re-ranking edits."""
    shown, raw, sizes, capacity = [], [], [], []
    consumed = offset = changed_spacing = 0
    status = "short"
    try:
        for start, end, size in segments(source, model._tokenizer):
            original = source[start:end]
            remaining = bits[consumed:]
            with redirect_stdout(io.StringIO()):
                result = model(original, remaining, **PARAMS)
            encoded = result["encoded_message"]
            if encoded != remaining[:len(encoded)].ljust(len(encoded), "0"):
                raise AssertionError("Unexpected upstream padding")
            consumed += min(len(remaining), len(encoded))
            sizes.append(size)
            capacity.append(len(encoded))
            upstream_text = result["stego_text"]
            clean = typography(original, upstream_text)
            changed_spacing += int(clean != upstream_text)
            shown.extend((source[offset:start], clean))
            raw.extend((source[offset:start], upstream_text))
            offset = end
            if consumed == len(bits):
                status = "ok"
                if not full:
                    break
    except ERRORS as error:
        status = type(error).__name__
    shown.append(source[offset:])
    raw.append(source[offset:])
    return ("".join(shown), "".join(raw), dict(status=status, written=consumed, sizes=sizes,
            capacity=capacity, formatted=changed_spacing, words=len(words(source[:offset]))))


def read(model, text, nbits):
    """Blind receiver. It never sees the expected bits or sender's metadata."""
    bits = ""
    sizes = []
    end = 0
    status = "short"
    try:
        for start, end, size in segments(text, model._tokenizer):
            sizes.append(size)
            bits += model.decode(text[start:end], **PARAMS)["decoded_message"]
            if len(bits) >= nbits:
                status = "byte" if nbits == 8 else "bits"
                break
    except ERRORS as error:
        status = type(error).__name__
    return dict(status=status, bits=bits[:nbits], sizes=sizes, words=len(words(text[:end])))


def timed(func, *args):
    wall, cpu = time.perf_counter(), time.process_time()
    result = func(*args)
    values = dict(seconds=round(time.perf_counter()-wall, 6),
                  cpu=round(time.process_time()-cpu, 6))
    return result, values


def spans(before, after):
    """An individual word at a fixed index is one edit for this substitution codec."""
    a, b = WORD_RE.findall(before), WORD_RE.findall(after)
    if len(a) == len(b):
        return [[i, i+1, i, i+1] for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return [[i, j, k, l] for t, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if t != "equal"]


def damage(text, i):
    match = list(WORD_RE.finditer(text))[i]
    replacement = "случай" if words(match.group()) == ("пример",) else "пример"
    return text[:match.start()] + replacement + text[match.end():]


def result(reader, text, target):
    value, times = timed(read, reader, text, len(target))
    call = value["status"]
    if call in ("byte", "bits"):
        value["status"] = "ok" if value["bits"] == target else "wrong"
    return dict(**value, **times)


def compare(sender, reader, text, message, full=False, details=False):
    target = binary(message)
    (out, raw, tx), times = timed(write, sender, text, target, full)
    tx.update(times)
    rx = result(reader, out, target)
    data = dict(tx=tx, rx=rx, success=tx["status"] == rx["status"] == "ok",
                output=digest(out), raw=digest(raw), words=len(words(out)))
    if details:
        data.update(edits=spans(text, out), raw_rx=result(reader, raw, target))
    return data, out


def attacks(reader, text, data, full):
    target = binary("h")
    n = len(words(text))
    points = {"first":0, "middle":n//2, "last":n-1}
    if not full:
        points.update({f"edit{j}":min(k, n-1) for j, (_, _, k, _) in enumerate(data["edits"])})
    out = {}
    for name, pos in points.items():
        out[name] = dict(index=pos, **result(reader, damage(text, pos), target))
    for name, variant in (
        ("upper", " ".join(text.upper().replace("Ё", "Е").split())),
        ("words", " ".join(words(text))),
        ("spaces", " ".join(text.split())),
    ):
        out[name] = result(reader, variant, target)
    return out


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "bert", "sources", "private", "report"):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true", help="Run the five pre-specified messages")
    group.add_argument("--aligned", action="store_true", help="Run the two further frozen.py messages")
    args = parser.parse_args()
    messages = ALIGNED if args.aligned else MESSAGES if args.extra else ()
    args.private.mkdir(parents=True, exist_ok=True)
    verify(HERE / "PLAN.md", PLAN_SHA)
    for name, expected in MODEL_SHA.items():
        verify(args.bert / name, expected)
    docs = list(documents(args.sources))
    start, cpu = time.perf_counter(), time.process_time()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cls = upstream(args.checkout)
    sender, reader = cls(str(args.bert)), cls(str(args.bert))
    rows = []
    report = dict(versions={k:version(k) for k in ["torch", "transformers", "nltk"]},
                  python=sys.version.split()[0], params=PARAMS, block=BLOCK, limit=LIMIT,
                  plan=PLAN_SHA, upstream=SOURCE_SHA, stopwords=STOP_SHA, model=MODEL_SHA,
                  load_seconds=time.perf_counter()-start, load_cpu=time.process_time()-cpu, rows=rows)

    def checkpoint(label):
        report.update(seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                      max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(args.report, report)
        print(label, round(report["seconds"], 2), round(report["cpu"], 2),
              report["max_rss_kib"], flush=True)

    for split, meta, text in docs:
        row = dict(id=meta["id"], source=meta["sha256"], split=split, words=meta["words"])
        rows.append(row)
        if messages:
            for msg in messages:
                row[msg], _ = compare(sender, reader, text, msg)
        else:
            row["source_rx"] = result(reader, text, binary("h"))
            private = {}
            for mode in ("prefix", "full"):
                row[mode], private[mode] = compare(sender, reader, text, "h", mode == "full", True)
            save(args.private / (meta["id"] + ".json"), private)
        checkpoint(meta["id"])
    if not messages:
        for row in rows:
            private = json.loads((args.private / (row["id"] + ".json")).read_bytes())
            for mode in ("prefix", "full"):
                data = row[mode]
                if data["success"]:
                    text = private[mode]
                    if digest(text) != data["output"]:
                        raise ValueError("Different generated string")
                    data["attacks"] = attacks(reader, text, data, mode == "full")
            checkpoint("edits " + row["id"])
    checkpoint("done")


if __name__ == "__main__":
    main()
