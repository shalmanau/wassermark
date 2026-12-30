"""Count independent training observations of grammatical alternations.

Counts are diagnostic. Only shared-lemma predicates meeting the frequency
condition in an explicit governed-complement construction are exported.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from research.meaning_lab.mine import DIGEST

SPANS = "e74abe564db8662451a679d090f05621fc4c4e65dddd2bd4b84a9a6046439512"
PAIRS = (
    ("но", "однако"), ("однако", "тем не менее"), ("потому что", "поскольку"),
    ("потому что", "так как"), ("поскольку", "так как"), ("хотя", "несмотря на то что"),
    ("в течение", "на протяжении"), ("в ходе", "во время"), ("в целях", "с целью"),
    ("по причине", "из-за"), ("в том числе", "включая"), ("и", "а также"),
    ("по", "согласно"), ("более", "свыше"), ("более", "больше"), ("менее", "меньше"),
    ("также", "тоже"), ("наиболее", "самый"), ("в котором", "где"),
    ("около", "примерно"), ("около", "примерно в"), ("в соответствии с", "согласно"),
    ("в результате", "вследствие"), ("кроме того", "помимо этого"), ("например", "к примеру"),
    ("в настоящее время", "сейчас"), ("для", "в целях"), ("для", "с целью"),
    ("не менее", "как минимум"),
)
_O = re.compile(r"\b([а-я-]+)( о том)?, что ([а-я-]+)\b")
_AND = re.compile(r"\b([а-я-]+)( и |, а также )([а-я-]+)\b")
_ALSO = re.compile(r"\b(в том числе|а также)( и)? ([а-я-]+)\b")
_LINK = re.compile(r"\b(?:является|являются) ((?:[а-я-]+ ){0,2}[а-я-]+)\b")
_DASH = re.compile(r" [—–-] ((?:[а-я-]+ ){0,2}[а-я-]+)\b")
_GOAL = re.compile(r"\b([а-я-]+)( для того)?, чтобы ([а-я-]+)\b")
_YEAR = re.compile(r"\b(\d{4})( году|-м| года|-го)\b")
_BOUND = re.compile(r"\b(более|менее)( чем)? (\d+)\b")
_REL = re.compile(r"\bкотор[а-я]+\b")
_PASSIVE = re.compile(r"\bбыл[аио]? ([а-я-]{3,}(?:[еая]н|т)[ыао]?)\b")
_FULL = re.compile(r"\b[а-я-]{2,}(?:[уюая]щ|вш|ш|нн|т|им|ем)(?:[аиыеуяо][а-я]{1,2})\b")
_FIN = re.compile(r"\b[а-я-]{2,}(?:л[аио]?|[еиуюая]т(?:ся)?)\b")


def checksum(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unknown input: {path}")


def observations(train):
    import pyarrow as pa
    import pyarrow.parquet as pq

    checksum(train, DIGEST)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    source = pq.ParquetFile(train)
    fields = ["original", "ru", "forward_entailment", "backward_entailment", "p_good"]
    for batch in source.iter_batches(4000, columns=fields, use_threads=False):
        for a, b, x, y, p in zip(*(c.to_pylist() for c in batch.columns), strict=True):
            if p >= 0.33 and min(x, y) >= 0.3:
                yield (a.lower().replace("ё", "е"), b.lower().replace("ё", "е"),
                       p >= 0.8 and min(x, y) >= 0.85)


def direct(spans):
    checksum(spans, SPANS)
    rows = {(a, b): [x, y, g, q] for a, b, x, y, g, q in json.loads(spans.read_bytes())}
    return [[a, b, *rows.get((a, b), [0, 0, 0, None])] for a, b in map(sorted, PAIRS)]


def inventory(train, spans):
    from pymorphy3 import MorphAnalyzer
    words = MorphAnalyzer()

    @lru_cache(maxsize=60000)
    def lemmas(word, pos):
        return frozenset(a.normal_form for a in words.parse(word)
                         if a.is_known and a.tag.POS == pos)

    @lru_cache(maxsize=4000)
    def nominal(group, case):
        return {p.normal_form for word in group.split() for p in words.parse(word)
                if p.tag.POS == "NOUN" and p.is_known and p.tag.case == case}

    counts = defaultdict(Counter)
    governors = defaultdict(Counter)
    for index, (x, y, high) in enumerate(observations(train), start=1):
        for a, b, d in ((x, y, "forward"), (y, x, "reverse")):
            seen = set()
            if " о том, что " in b and ", что " in a:
                plain = {(v, w) for v, part, w in _O.findall(a) if not part}
                expanded = {(v, w) for v, part, w in _O.findall(b) if part}
                for v, w in plain & expanded:
                    forms = lemmas(v, "VERB")
                    if len(forms) == 1:
                        seen.add("governed_that")
                        gov = governors[next(iter(forms))]
                        gov[d] += 1
                        gov["high"] += high
            if ("является " in a or "являются " in a) and (dashes := _DASH.findall(b)):
                nouns = set().union(*(nominal(group, "ablt") for group in _LINK.findall(a)))
                if any(nominal(group, "nomn") & nouns for group in dashes):
                    seen.add("nominal_predicate")
            if " для того, чтобы " in b and ", чтобы " in a:
                plain = {(v, w) for v, c, w in _GOAL.findall(a) if not c}
                expanded = {(v, w) for v, c, w in _GOAL.findall(b) if c}
                if plain & expanded:
                    seen.add("purpose_clause")
            if "в том числе и " in b or "а также и " in b:
                plain = {(v, w) for v, c, w in _ALSO.findall(a) if not c}
                expanded = {(v, w) for v, c, w in _ALSO.findall(b) if c}
                if plain & expanded:
                    seen.add("optional_additive")
            if ", а также " in b and " и " in a:
                plain = {(v, w) for v, c, w in _AND.findall(a) if c == " и "}
                expanded = {(v, w) for v, c, w in _AND.findall(b) if c != " и "}
                if plain & expanded:
                    seen.add("coordination")
            if ("-м" in b or "-го" in b) and " год" in a:
                complete = {(v, c) for v, c in _YEAR.findall(a) if c.startswith(" ")}
                reduced = {(v, c) for v, c in _YEAR.findall(b) if c.startswith("-")}
                for suffix, noun in [("-м", " году"), ("-го", " года")]:
                    if any((v, suffix) in reduced for v, c in complete if c == noun):
                        seen.add("year"+suffix)
            if "ее чем " in b:
                plain = {(v, w) for v, c, w in _BOUND.findall(a) if not c}
                expanded = {(v, w) for v, c, w in _BOUND.findall(b) if c}
                if plain & expanded:
                    seen.add("numeric_bound")
            if "был" in b and (shorts := _PASSIVE.findall(b)):
                parts = set().union(*(lemmas(t, "PRTS") for t in shorts))
                if parts and any(lemmas(v, "VERB") & parts for v in _FIN.findall(a)):
                    seen.add("passive")
            if "котор" in a and "котор" not in b and _REL.search(a) and (full := _FULL.findall(b)):
                parts = set().union(*(lemmas(t, "PRTF") for t in full))
                if parts and any(lemmas(v, "VERB") & parts for v in _FIN.findall(a)):
                    seen.add("relative")
                if parts and any(lemmas(t, "PRTS") & parts for t in _PASSIVE.findall(a)):
                    seen.add("passive_relative")
            for key in sorted(seen):
                counts[key][d] += 1
                counts[key]["high"] += high
        if index % 100000 == 0:
            print(index, round(time.process_time(), 1), flush=True)
    governor_summary = {k: v for k, v in sorted(governors.items())
                        if v["forward"] + v["reverse"] >= 3}
    return dict(rows=index, spans=direct(spans), observations=dict(sorted(counts.items())),
                verbs=governor_summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "spans", "output"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    result = inventory(opt.train, opt.spans)
    opt.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["rows"], result["observations"], len(result["verbs"]))
