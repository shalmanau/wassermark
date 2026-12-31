"""One-way reader benchmark. Pipe ONLY rewritten strings to the subprocess.

Every input line is a JSON string. No cover texts, expected messages,
encoder state, trial IDs, seeds or model weights are required or loaded.
"""

from __future__ import annotations

import json
import sys
import time

from wassermark.meaning_protocol import Conflict
from wassermark.meaning_protocol import recover as read
from wassermark.meaning_text import WORD_RE


def perturbations(text):
    yield "copy", text
    yield "retyped", " ".join(text.lower().replace("ё", "е").split())
    # One lexical substitution within one group, preserving punctuation.
    # This is a channel stress test, not a meaning-preserving paraphrase.
    choices = [
        m
        for m in WORD_RE.finditer(text)
        if len(m[0]) > 3 and m[0].isalpha() and m[0].lower() != "иначе"
    ]
    if choices:
        for i, k in enumerate([len(choices) // 6, len(choices) // 2, 5 * len(choices) // 6]):
            a, b = choices[k].span()
            yield "word" + str(i), text[:a] + "иначе" + text[b:]


def result(s):
    start = time.perf_counter()
    found = read(s)
    dt = time.perf_counter() - start
    if isinstance(found, Conflict):
        return dict(status="ambiguous", seconds=dt)
    if found is None:
        return dict(status="empty", seconds=dt)
    return dict(
        status="tentative" if found.tentative else "ok",
        value=found.message,
        method=found.method,
        corrected=found.corrected,
        seconds=dt,
    )


if __name__ == "__main__":
    for line in sys.stdin:
        text = json.loads(line)
        if not isinstance(text, str):
            raise TypeError("Expected only the marked string")
        out = {name: result(s) for name, s in perturbations(text)}
        print(json.dumps(out, ensure_ascii=False), flush=True)
