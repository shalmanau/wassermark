"""Reproduce the corpus diagnostics used by S154, using local S87 artifacts only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from wassermark.meaning_forms import _AVOID_FORMAL_DEGREE, _LIGHT
from wassermark.meaning_syntax import _morphology


CORPUS_SHA256 = "d2f59c343b79ab073b280352ddc3acbd644555bd36215e1928bca15c31ab192d"
SPANS_SHA256 = "e74abe564db8662451a679d090f05621fc4c4e65dddd2bd4b84a9a6046439512"
DEGREE = re.compile(
    r"\b(сам(?:ый|ой|ая|ого|ых|ыми|ым|ое|ую|ые|ом|ому|ою)|наиболее)\s+([а-яё]+)\b"
)
TOKEN = re.compile(r"[а-яё]+(?:-[а-яё]+)*|[^\sа-яё]")
LOCATIVE = re.compile(r"([а-яё]+), (где|(?:в|на) котор(?:ом|ых|ой))\b")


def verify(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"{path} differs from S87 input")


@lru_cache(maxsize=16384)
def adjectival(w):
    return next(
        (
            x.normal_form
            for x in _morphology().parse(w)
            if x.is_known and x.tag.POS == "ADJF" and "Qual" in x.tag
        ),
        None,
    )


def extract_degrees(rows):
    # The same expression in both translations counts once per pair.
    seen = set()
    for row in rows:
        if not any(w in row for w in ("сам", "наиб", "Сам", "Наиб")):
            continue
        for word, head in DEGREE.findall(row.lower()):
            if value := adjectival(head):
                seen.add((value, word == "наиболее"))
    return seen


@lru_cache(maxsize=24000)
def nominal(word):
    return next(
        (
            x.normal_form
            for x in _morphology().parse(word)
            if x.is_known and x.tag.POS == "NOUN"
        ),
        None,
    )


def locatives(a, b=""):
    """Collect noun antecedents. Keep at most one event per surface per pair."""
    s = a + " " + b
    if not any(z in s for z in (", где", ", в котор", ", на котор")):
        return
    for form, rel in sorted(set(LOCATIVE.findall(s.lower()))):
        if lemma := nominal(form):
            yield lemma, rel.split()[0]


def inspect_locatives(counts, dev):
    """A lexical upper bound, before ruling out non-spatial senses."""
    out = {"antecedents": len(counts)}
    if dev:
        hits = 0
        texts = 0
        for line in dev.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts += 1
            for lemma, prep in locatives(row["text"]):
                entry = counts.get(lemma, Counter())
                if prep != "где" and entry[prep] >= 3 and entry["где"] >= 3:
                    hits += 1
        out.update(
            dev_sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),
            dev_documents=texts,
            candidate_noun_phrases=hits,
        )
    return out


@lru_cache(maxsize=60000)
def parses(word):
    return tuple(
        (
            str(x.tag.POS),
            x.normal_form,
            str(x.tag.number),
            str(x.tag.case),
            str(x.tag.gender),
            str(x.tag.aspect),
            str(x.tag.tense),
            str(x.tag.person),
            str(x.tag.mood),
        )
        for x in _morphology().parse(word)
        if x.is_known and x.tag.POS in {"VERB", "INFN", "NOUN"}
    )


def first_difference(it):
    return next((i for i, (x, y) in enumerate(it) if x != y), None)


def frame(a, b):
    """Diagnostic case-frame match only. A shared noun is not proof of valency."""
    a, b = TOKEN.findall(a.lower()), TOKEN.findall(b.lower())
    i = first_difference(zip(a, b))
    if i is None:
        return
    tail = first_difference(zip(reversed(a[i:]), reversed(b[i:])))
    if tail is None:
        return
    x, y = a[i : len(a) - tail], b[i : len(b) - tail]
    if not (2 <= len(x) <= 5 and 2 <= len(y) <= 5 and i + tail >= 3):
        return
    if (
        not all(word.isalpha() for word in (x[0], y[0], x[-1], y[-1]))
        or x[-1][:2] != y[-1][:2]
    ):
        return
    vx = next((v for v in parses(x[0]) if v[0] in {"VERB", "INFN"}), None)
    if not vx:
        return
    vy = next((v for v in parses(y[0]) if v[0] == vx[0] and v[2:] == vx[2:]), None)
    if not vy:
        return
    for nx in parses(x[-1]):
        if nx[0] != "NOUN":
            continue
        for ny in parses(y[-1]):
            if nx[:3] == ny[:3] and nx[3] != ny[3]:
                return tuple(sorted(((vx[1], nx[3]), (vy[1], ny[3])))), nx[1]


def light_verbs(spans):
    """Summarise the attested light verb, object and compact verb lemmas."""
    parse = lru_cache(maxsize=24000)(_morphology().parse)
    support = Counter()
    necessity = 0
    for a, b, x, y, h, q in json.loads(spans.read_bytes()):
        if h <= 0 or q < 0.6:
            continue
        if {a, b} == {"необходимо", "нужно"}:
            necessity += x + y
        if a.count(" ") + b.count(" ") != 1:
            continue
        source, dest = (a, b) if " " in a else (b, a)
        v, o = source.split()
        left, obj, r = [parse(word)[0] for word in (v, o, dest)]
        if (
            left.tag.POS not in ("VERB", "INFN", "GRND", "PRTF", "PRTS")
            or obj.tag.POS != "NOUN"
            or r.tag.POS != left.tag.POS
            or left.tag.aspect != r.tag.aspect
        ):
            continue
        if not all(
            getattr(left.tag, f) == getattr(r.tag, f)
            for f in ("person", "gender", "tense", "number", "mood")
        ):
            continue
        support[left.normal_form, obj.normal_form, r.normal_form] += x + y
    applied = {}
    for v, o, b, _ in _LIGHT:
        noun = parse(o)[0].normal_form
        applied[f"{v} {o} / {b}"] = support[v, noun, b]
    return {
        "candidate_frames": len(support),
        "selected_support": applied,
        "necessity": necessity,
    }


def derive(corpus, spans, dev=None):
    verify(corpus, CORPUS_SHA256)
    verify(spans, SPANS_SHA256)
    pa.set_cpu_count(1)
    counts = defaultdict(lambda: [0, 0])
    places = defaultdict(Counter)
    frames = defaultdict(Counter)
    n = 0
    columns = ["original", "ru", "forward_entailment", "backward_entailment", "p_good"]
    source = pq.ParquetFile(corpus)
    for batch in source.iter_batches(7000, columns=columns, use_threads=False):
        for a, b, x, y, p in zip(*map(lambda c: c.to_pylist(), batch.columns)):
            for lemma, formal in extract_degrees((a, b)):
                counts[lemma][formal] += 1
            for lemma, prep in locatives(a, b):
                places[lemma][prep] += 1
            if min(x, y) < 0.6 or p < 0.55:
                continue
            n += 1
            if result := frame(a, b):
                k, z = result
                frames[k][z] += 1
    excluded = {
        k: v for k, v in sorted(counts.items()) if sum(v) >= 20 and v[1] * 40 < sum(v)
    }
    if set(excluded) != _AVOID_FORMAL_DEGREE:
        raise ValueError("the runtime exclusion set no longer matches the S87 evidence")
    return {
        "corpus_sha256": CORPUS_SHA256,
        "spans_sha256": SPANS_SHA256,
        "rows": source.metadata.num_rows,
        "light": light_verbs(spans),
        "locatives": inspect_locatives(places, dev),
        "degrees": {"lemmas": len(counts), "excluded": excluded},
        "case_frames": {
            "eligible_rows": n,
            "unique_frames": len(frames),
            "max_noun_count": max(len(z) for z in frames.values()),
            "at_least_three_noun_lemmas": [
                {"frames": k, "distinct_nouns": len(z), "observations": sum(z.values())}
                for k, z in sorted(frames.items())
                if len(z) >= 3
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="local S87 train parquet")
    parser.add_argument(
        "spans", type=Path, help="JSON from research/meaning_lab/mine.py"
    )
    parser.add_argument(
        "--dev", type=Path, help="optional development data for the locative probe"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            derive(args.corpus, args.spans, args.dev), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
