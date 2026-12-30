"""Additional attestation of syntactic environments in training originals."""
from collections import Counter, defaultdict
from functools import lru_cache
import argparse
import json
from pathlib import Path
import re

from .evidence import observations, _O

_NORM = re.compile(r"\b(согласно|в соответствии с) ([а-я-]+)\b")
_TIME = re.compile(r"\b[0-2]?\d:[0-5]\d (по )?([а-я-]+) времени\b")
_ROLE = re.compile(r"\b(работа[а-я]+|служи[а-я]+) (в качестве )?([а-я-]+)\b")


def inventory(train):
    from pymorphy3 import MorphAnalyzer
    morphology = MorphAnalyzer()

    @lru_cache(maxsize=16000)
    def forms(word, pos, case=None):
        return {p.normal_form for p in morphology.parse(word)
                if p.tag.POS == pos and p.is_known and (case is None or p.tag.case == case)}

    gov = defaultdict(Counter)
    norms = defaultdict(Counter)
    clocks = defaultdict(Counter)
    roles = defaultdict(Counter)
    for source, target, _ in observations(train):
        for x, text in (("x", source), ("y", target)):
            if ", что " in text:
                for word, phrase, _ in _O.findall(text):
                    values = forms(word, "VERB")
                    if len(values) == 1:
                        gov[next(iter(values))][x + ("_prep" if phrase else "_plain")] += 1
            if "согласно" in text or "соответствии с " in text:
                for prep, word in _NORM.findall(text):
                    values = forms(word, "NOUN", "datv" if prep == "согласно" else "ablt")
                    if len(values) == 1:
                        norms[next(iter(values))][x + ("_dat" if prep == "согласно" else "_ins")] += 1
            if ":" in text and " времени" in text:
                for prep, word in _TIME.findall(text):
                    values = forms(word, "ADJF", "datv" if prep else "gent")
                    if len(values) == 1:
                        clocks[next(iter(values))][x + ("_dat" if prep else "_gen")] += 1
            if "работа" in text or "служи" in text:
                for verb, prep, word in _ROLE.findall(text):
                    verbs = forms(verb, "VERB")
                    values = forms(word, "NOUN", "gent" if prep else "ablt")
                    if len(verbs) == len(values) == 1:
                        roles[next(iter(verbs))][x + ("_gen" if prep else "_ins")] += 1

    def both(counts, primary, secondary, n):
        return {k: v for k, v in sorted(counts.items())
                if v["x_"+primary] >= n and v["x_"+secondary] >= n}

    return dict(verbs=both(gov, "prep", "plain", 3), norms=both(norms, "dat", "ins", 2),
                clocks=dict(sorted(clocks.items())), roles=dict(sorted(roles.items())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    result = inventory(opt.train)
    opt.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print({k:len(v) for k,v in result.items()})
