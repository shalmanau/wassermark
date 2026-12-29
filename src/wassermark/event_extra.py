"""Public bilingual extension from 161 to 187 symbols per event role (S23c+).

The original dictionary entries retain their IDs. This module does not choose
between readers. Select the dictionary before seeing any detection scores.
"""
from functools import lru_cache
import json
from pathlib import Path

from . import event_text as base
from .entities import normalize

Q = 187


def _extend(additions):
    rows = []
    lookup = base.aliases().copy()
    for role, (known, new) in enumerate(zip(base.vocabulary(), additions, strict=True)):
        for i, record in enumerate(new, start=len(known)):
            forms = record["aliases"]
            if not forms or any(not word.isalpha() or normalize(word) != word for word in forms):
                raise ValueError(f"Unnormalized alias at ({role}, {i})")
            if not all(normalize(record[field]) in forms for field in ("en", "ru", "form")):
                raise ValueError(f"Missing canonical alias at ({role}, {i})")
            for word in forms:
                if lookup.setdefault(word, (role, i)) != (role, i):
                    raise ValueError(f"Ambiguous entity {word}")
        rows.append((*known, *new))
    return tuple(rows), lookup


@lru_cache(maxsize=1)
def _load():
    result = _extend(json.loads(Path(__file__).with_suffix(".json").read_bytes()))
    if any(len(column) != Q for column in result[0]):
        raise ValueError("Incorrect extended event vocabulary length")
    return result


def vocabulary():
    return _load()[0]


def aliases():
    return _load()[1]


def terms(events, lang="en"):
    return base.terms(events, lang, dictionary=vocabulary())


def render(events, lang="en"):
    return base.render(events, lang, dictionary=vocabulary())


def extract(text):
    return base.extract(text, lexicon=aliases())
