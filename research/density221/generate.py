"""Generate forward-only edges for the next ten articles, never look at payloads."""

import argparse
from pathlib import Path
import json
from time import perf_counter
from threading import Lock
from research.holdout198.cache import documents, fetch
from research.landmark214.live import load, prefetch
from research.mixtures212.generate import pool
from research.expand218.generate import enrich
from wassermark.meaning_native import safe_bank, prepare, preserve_speech


def lattice(text, bank, forward, workers=1):
    rows = pool(text, bank)
    prefetch([v["text"] for r in rows for v in r["values"]], forward, workers, 1)
    for r in rows:
        for v in r["values"]:
            v["after"] = forward(" ".join(v["text"].split()))
    doc = enrich(dict(text=text, rows=rows), bank)
    prefetch(
        [v["text"] for r in doc["rows"] for v in r["values"]], forward, workers, 10
    )
    for r in doc["rows"]:
        for v in r["values"][r["old"] :]:
            v["after"] = forward(" ".join(v["text"].split()))
    return doc


def generate(data, out, model, tokenizer, start, stop, workers):
    out.mkdir(exist_ok=True, parents=True)
    F = load(model, tokenizer, workers)
    lock = Lock()
    for i, did, _, text in documents(data / "test.jsonl", start, stop, [1000]):
        dest = out / f"{i}.json"
        if dest.exists():
            continue
        tick = perf_counter()
        raw, _ = fetch(data / "cache" / "1000" / (did + ".json"), text)
        bank = preserve_speech(text, safe_bank(text, prepare(text, raw)))
        file = out / f"{i}.jsonl"
        file.touch()
        memo = dict(map(json.loads, file.read_text().splitlines()))
        with file.open("a") as sink:

            def forward(s):
                if s not in memo:
                    new = F(s)
                    with lock:
                        memo[s] = new
                        print(
                            json.dumps([s, new], ensure_ascii=False),
                            file=sink,
                            flush=True,
                        )
                return memo[s]

            doc = lattice(text, bank, forward, workers)
        doc.update(index=i, id=did)
        dest.write_text(json.dumps(doc, ensure_ascii=False))
        print(i, len(memo), round(perf_counter() - tick, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out", "model", "tokenizer"):
        p.add_argument(k, type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
