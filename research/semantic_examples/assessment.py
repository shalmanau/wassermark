"""Paired measurements for the blind S13 pilot. No post hoc parser changes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from research.semantic_payload.alias_edit import distance, words

from .blind import ARMS, MODELS, READERS, collect, digest, dump, inputs
from .pilot import CUTS
from .quantity import mentions
from .reader import Matcher, METHODS
from .transform import verify
from .worlds import DOMAINS, book, book_mask

MODES = ("Clean", "PAWS", "RU", "Back", "Independent")


def check_roles(text: str, domain: int, index: int) -> str:
    """Descriptive diagnostic for the parser's recognition of known facts.

    For this grammar each recognized occurrence has exactly one measurement.
    No expected value or domain is ever used in matcher.match.
    """
    have = {q for m in mentions(text) for q in m.quantities}
    return "".join(str(int(q in have)) for q in DOMAINS[domain].quantities(index))


def compare(matcher: Matcher, texts: dict, truth: dict) -> dict:
    key = book_mask(book(truth["key_seed"]))
    source = words(texts["Clean"])
    domain = next(i for i, d in enumerate(DOMAINS) if d.name == truth["domain"])
    out = {}
    for mode in MODES:
        text = texts[mode]
        st = time.process_time_ns()
        results = matcher.match(text)
        ps = {name: obj.pvalue(key) for name, obj in results.items()}
        ns = time.process_time_ns() - st
        tokens = words(text)
        any2 = results["Any2"]
        out[mode] = dict(words=len(tokens), change=distance(tokens, source)/max(1, len(source)),
                         roles=check_roles(text, domain, truth["index"]),
                         p={k:float(v) for k,v in ps.items()},
                         counts=[sum(any2.counts(2)), sum(any2.counts(3))],
                         level=any2.max_level(key), cpu_ns=ns)
    return out


def summarize(rows: list) -> dict:
    out = {}
    for model in MODELS:
        for arm in ARMS:
            records = [r for r in rows if r["model"] == model and r["arm"] == arm]
            if not records:
                raise ValueError(f"empty {model}/{arm}")
            stats = dict(n=len(records), good=sum(r["quality"] for r in records),
                         repetitive=sum(r["repetitive"] for r in records),
                         manual2=sum(r["manual"].count("1") >= 2 for r in records),
                         manual3=sum(r["manual"] == "111" for r in records))
            variants = {}
            for mode in MODES:
                stats_mode = [r["recognition"][mode] for r in records]
                typed = [item["roles"].count("1") for item in stats_mode]
                measurements = dict(words=statistics.mean(r["words"] for r in stats_mode),
                    change=statistics.mean(r["change"] for r in stats_mode),
                    roles=sum(typed), pair=sum(j>=2 for j in typed), triple=sum(j==3 for j in typed),
                    median_us=statistics.median(r["cpu_ns"] for r in stats_mode)/1000)
                for name, level in CUTS.items():
                    measurements[name] = {m:sum(r["p"][m] <= float(level) for r in stats_mode)
                                          for m in METHODS}
                    if mode == "Clean":
                        measurements[name]["joint"] = sum(
                            bool(r["quality"]) and r["manual"] == "111"
                            and r["recognition"]["Clean"]["p"]["Any2"] <= float(level)
                            for r in records)
                variants[mode] = measurements
            out[f"{model}/{arm}"] = dict(**stats, modes=variants)
    return out


def measure(ar: Path, fast: Path, folder: Path, roles: Path, dest: Path):
    results, truth = inputs((ar, fast))
    texts = verify(ar, fast, folder)
    reviews = collect(folder)
    manual = json.loads(roles.read_text())
    if not set(results)==set(reviews)==set(texts)==set(manual):
        raise ValueError("modified or incomplete case set")
    manifest = json.loads((folder / "audit_meta.json").read_text())
    for name, path in (("ar", ar), ("fast", fast)):
        if manifest[name] != digest(path):
            raise ValueError("generations changed during audit")
    for reader in READERS:
        manifest[reader] = {f:digest(folder/reader/f) for f in ("grades.json", "ru.json")}
    manifest["manual"] = digest(roles)
    manifest["editor"] = json.loads((folder / "editor_meta.json").read_text())
    matcher = Matcher()
    rows = []
    for model in MODELS:
        for item in truth:
            k = f"{model}/{item['source']}/{item['arm']}"
            audit = reviews[k]
            if results[k]["text"] != texts[k]["Clean"]:
                raise ValueError("editor changed source text")
            texts[k]["Independent"] = audit["ru"]
            facts = manual[k]
            if not isinstance(facts, str) or len(facts) != 3 or set(facts) - set("01"):
                raise ValueError("semantic roles must be three binary digits")
            rows.append(dict(model=model, arm=item["arm"], source=item["source"],
                             quality=audit["good"], repetitive=audit["grade"]["repetitive"],
                             manual=facts, reader=audit["reader"], id=audit["id"],
                             recognition=compare(matcher, texts[k], item)))
    stats = summarize(rows)
    gate = all(stats[f"{m}/marked"]["modes"]["Clean"]["0.1%"]["joint"] >= 5 for m in MODELS)
    report = dict(inputs=manifest, gate=gate, summary=stats, rows=rows)
    print("counts pass", gate, "report", dump(dest, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ar", "fast", "folder", "roles", "dest"):
        parser.add_argument(name, type=Path)
    measure(**vars(parser.parse_args()))
