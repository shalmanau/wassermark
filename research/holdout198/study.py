"""Reproducible, text-blind RU evaluation. Keep texts in the local working copy."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from research.holdout198.cache import documents, fetch
from research.holdout198.attacks import local
from research.mixture196.pilot import corruptions
from wassermark.meaning_boundary import columns, bound
from wassermark.meaning_channel import recover, receive_fixed
from wassermark.meaning_literal import protected_frame, literal
from wassermark.meaning_native import checked_write, prepare, safe_bank
from wassermark.meaning_protocol import recover as old_read, Found
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_text import Encoded, apply, words, SEED, _Profile, _pieces
from wassermark.meaning_transport import write, send_fixed

SET_HASH = "03f992803022689a219c95b52690fb78fd5154e17f1d7e83f9c7c624d0bfdf46"
EVAL_HASH = "46f235cc61eb177684e9cf35d05718883d2c284a172845370f68a2eef8ba3009"


def digest(t):
    return sha256(t.encode()).hexdigest()


def messages(index, did, sentences):
    rng = Random(154000 + int(did))
    payloads = {f"raw{i}": rng.randbytes(4).hex() for i in range(3)}
    for bits in (40, 48, 64):
        payloads[f"len{bits}"] = (
            Random(1980000 + 101 * int(did) + bits).randbytes(bits // 8).hex()
        )
    payloads.update(pair=sentences[index], phrase="встретимся завтра", word="спасибо")
    return payloads


def schedule(n):
    for method in ("new", "old"):
        for name in ("raw0", "word"):
            yield method, name
        if n == 1000:
            for name in ("raw1", "raw2", "pair", "phrase", "len40", "len48", "len64"):
                yield method, name
    for method in ("fixedN", "fixedP", "fixedR"):
        yield method, "raw0"
    if n == 1000:
        yield "forceG", "raw0"
        for name in ("len40", "len48", "len64"):
            yield "fixedN", name
        for name in ("word", "pair", "phrase"):
            yield "noLM", name


def protected(text, msg, bank):
    """S193, forcing G. Use the same reviewing search and its exact old reader."""
    pr = _Profile(_pieces(text), True, SEED)
    code = protected_frame(pr, literal(msg))
    if not code:
        return
    goal, width = code
    style = ReviewCost(text)
    opts, ops = columns(pr, bank, width)
    need = (goal ^ pr.value()) % (1 << width)
    for edits in sorted(style.search(opts, ops, need, width), key=style.price):
        marked = apply(text, edits)
        if old_read(marked) == Found(msg, "G"):
            return Encoded(marked, edits, True, width)


def produce(method, text, msg, bank, safe):
    if method == "new":
        return write(text, msg, safe)
    if method == "old":
        return checked_write(text, msg, bank)
    if method == "noLM":
        from unittest.mock import patch

        with patch("wassermark.meaning_message.language.pack", return_value=None):
            return write(text, msg, safe)
    if method == "forceG":
        return protected(text, msg, safe)
    if method.startswith("fixed"):
        return send_fixed(text, int(msg, 16), len(msg) * 4, safe, mode=method[-1])
    raise ValueError(method)


def read(method, text, msg):
    if method.startswith("fixed"):
        out = receive_fixed(text, len(msg) * 4, method[-1])
        return (
            ("ok" if out == int(msg, 16) else "wrong") if out is not None else "miss"
        ), method[-1]
    if method == "noLM":
        from unittest.mock import patch

        with patch("wassermark.meaning_message.language.pack", return_value=None):
            got = recover(text)
    else:
        got = (old_read if method in ("old", "forceG") else recover)(text)
    if not isinstance(got, Found) or got.tentative:
        return "miss", ""
    return ("ok" if got.message == msg else "wrong"), got.method


def damage(t, did, source, q, full):
    if full:
        yield from corruptions(t, did)
        yield "typed", " ".join(t.lower().replace("ё", "е").split()).upper()
        edits = list(q.edits)
        del edits[Random(198781 + int(did)).randrange(len(edits))]
        yield "undo", apply(source, edits)
    else:
        yield from local(t, did).items()


def trial(did, text, method, name, msg, raw, safe, style, dest, full):
    then = perf_counter()
    q = produce(method, text, msg, raw, safe)
    result = {"seconds": round(perf_counter() - then, 6), "clean": "refused"}
    if q is None:
        return result
    assert q.edits and apply(text, q.edits) == q.text
    then = perf_counter()
    status, mode = read(method, q.text, msg)
    sec = perf_counter() - then
    result.update(
        clean=status,
        mode=mode,
        reading=round(sec, 6),
        write_bits=q.width,
        changed=len(q.edits),
        cost=style.price(q.edits),
        words=len(words(q.text)),
        sha=digest(q.text),
    )
    if full:
        base = dest / (did + "-" + method)
        base.with_suffix(".txt").write_text(q.text)
        base.with_suffix(".json").write_text(
            json.dumps([asdict(e) for e in q.edits], ensure_ascii=False)
        )
    if status == "ok":
        for key, t in damage(q.text, did, text, q, full):
            result[key] = read(method, t, msg)[0]
    return result


def run(source, cache, pairs, dest, start, stop, shard, workers, lengths, part, smoke):
    if not smoke:
        assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    assert sha256(pairs.read_bytes()).hexdigest() == SET_HASH
    phrasebook = [t for n, tid, t in json.loads(pairs.read_bytes()) if n == 2]
    dest.mkdir(exist_ok=True, parents=True)
    for i, did, n, text in documents(source, start, stop, lengths):
        if i % workers != shard:
            continue
        path = dest / f"{i:03d}-{n}.metrics"
        msg = messages(i, did, phrasebook)
        sourcebank, elapsed = fetch(cache / str(n) / (did + ".json"), text)
        then = perf_counter()
        raw = prepare(text, sourcebank)
        safe = safe_bank(text, raw)
        tprepare = perf_counter() - then
        style = ReviewCost(text)
        row = dict(
            index=i,
            id=did,
            n=n,
            words=len(words(text)),
            choices=len(safe),
            proposal=elapsed,
            prepare=tprepare,
            capacity=round(bound(text, safe), 4),
            sha=digest(text),
            trials={},
        )
        if path.exists():
            prior = json.loads(path.read_bytes())
            assert prior["sha"] == row["sha"] and prior["id"] == did
            row = prior
        for mode, name in schedule(n):
            key = mode + "-" + name
            if key in row["trials"] or (
                (part == "main" and name != "raw0")
                or (part == "extra" and name == "raw0")
            ):
                continue
            row["trials"][key] = trial(
                did,
                text,
                mode,
                name,
                msg[name],
                raw,
                safe,
                style,
                dest,
                name == "raw0" and n == 1000,
            )
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            temp.replace(path)
        print(i, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "cache", "pairs", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=80)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part", choices=("main", "extra", "all"), default="all")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--lengths", nargs="+", type=int, default=[1000, 750, 500])
    run(**vars(p.parse_args()))
