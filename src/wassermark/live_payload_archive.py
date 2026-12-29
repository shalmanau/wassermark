"""Published S38-G answers. Read the supplied text with one public H key."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .live_experimental import Experimental
from .live_mark import MarkError
from .wordcode import words

_ROOT = Path(__file__).resolve().parents[2] / "research" / "payload_boundary"
_WIDTHS = {"plain": 0, "local": 0, "local8": 8, "local16": 16}
# Frozen in S38-G workload.py. All four conditions of a question share
# the same seed. The condition must never limit the reader's 0/8/16 search.
_SEEDS = {f"s38-{q+1:02d}-{arm}": 380501 + q for q in range(12) for arm in _WIDTHS}


def _name(row):
    return f's38-{row["source"]+1:02d}-{row["arm"]}'


@lru_cache(maxsize=1)
def _catalogue():
    results = {}
    for line in (_ROOT / "gpu_input.jsonl").read_text(encoding="utf-8").splitlines():
        spec = json.loads(line)
        name = _name(spec)
        if spec["key"] != _SEEDS[name] or spec["bits"] != _WIDTHS[spec["arm"]]:
            raise ValueError("Inconsistent S38-G task")
        results[name] = dict(id=name, question=spec["prompt"], lang="ru", model="ar4",
                             arm=spec["arm"], bits=spec["bits"])
    if results.keys() != _SEEDS.keys():
        raise ValueError("Incomplete S38-G tasks")
    return results


@lru_cache(maxsize=1)
def _answers():
    answers = {}
    for row in json.loads((_ROOT / "gpu_answers.json").read_bytes())["answers"]:
        name = _name(row)
        if row["key"] != _SEEDS[name] or row["bits"] != _WIDTHS[row["arm"]]:
            raise ValueError("Inconsistent S38-G answer")
        item = dict(text=row["text"], expected=row["payload"])
        if row["natural"] is not None:
            item["edited"] = row["natural"]
        answers[name] = item
    if answers.keys() != _SEEDS.keys():
        raise ValueError("Incomplete S38-G answers")
    return answers


def _seed(id):
    if not isinstance(id, str) or id not in _SEEDS:
        raise MarkError("Выберите опубликованный пример передачи числа S38.")
    return _SEEDS[id]


class PayloadArchive:
    def __init__(self, tok):
        @lru_cache(maxsize=3)
        def reader(seed):
            return Experimental(tok, np.random.default_rng([8, seed]).bytes(32))
        self._reader = reader

    def examples(self):
        return [_catalogue()[name].copy() for name in _SEEDS]

    def load(self, id):
        _seed(id)
        return {**_catalogue()[id], **_answers()[id]}

    def detect(self, id, text, alpha=.01):
        seed = _seed(id)
        if not isinstance(text, str) or len(text) > 24_000 or len(words(text)) > 600:
            raise MarkError("Нужен текст до 600 слов и до 24 000 символов.")
        return self._reader(seed).detect("heads", text, alpha)
