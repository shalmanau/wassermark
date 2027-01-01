"""Blind observations of plain text. One sentence need not equal one group."""

from collections import Counter
from functools import lru_cache
import re
from wassermark.meaning_text import words, SEED, _digest
from wassermark.meaning_rank import RULES, features
from .algebra import parity

KEY = SEED + b"/mixture212/"
CUT = re.compile(r"[.!?…\n]+")


@lru_cache(maxsize=131072)
def weight(token):
    return _digest(KEY, token.encode()) & 65535


def charges(s, voice):
    for group in CUT.split(s):
        w = words(group)
        if not w:
            continue
        if voice == "words":
            for a in w:
                yield "W" + a
            continue
        for x, y in zip(("",) + w, w + ("",)):
            if voice == "dense":
                yield x + " " + y
            elif voice == "rank":
                for gate, detail in features(x, y):
                    if gate in RULES:
                        yield gate + "\0" + detail
            else:
                for gate, detail in features(x, y):
                    if gate in voice:
                        yield gate + "\0" + detail


def value(s, voice):
    return parity(weight(token) for token in charges(s, voice))


def entries(doc):
    text = doc["text"]
    for i, r in enumerate(doc["rows"]):
        start = r["start"]
        end = start + len(r["values"][0]["text"])
        assert text[start:end] == r["values"][0]["text"]
        last = i + 1 == len(doc["rows"])
        gap = text[end : len(text) if last else doc["rows"][i + 1]["start"]]
        assert not gap.strip()
        yield r["values"], gap, last


def good(item, gap, last):
    return last or all(
        re.search(r"[.!?…\n][^\w]*$", item[k] + gap) for k in ("text", "after")
    )


def training(docs):
    """Estimate the recurring stable edits per noisy sentence of each gate."""
    for doc in docs:
        for vs, _, _ in entries(doc):

            def observed(s):
                out = set()
                for g in CUT.split(s):
                    w = words(g)
                    if w:
                        for x, y in zip(("",) + w, w + ("",)):
                            for z in features(x, y):
                                if z in out:
                                    out.remove(z)
                                else:
                                    out.add(z)
                return out

            a, b = [observed(vs[0][field]) for field in ("text", "after")]
            noisy = {k for k, _ in a ^ b}
            robust = set()
            for v in vs[1:]:
                c, d = [observed(v[field]) for field in ("text", "after")]
                robust |= {k for k, _ in ((a ^ c) & (b ^ d)) - ((a ^ b) | (c ^ d))}
            yield doc["id"], noisy, robust - noisy


def vocabulary(docs, min_support, threshold):
    noise = Counter()
    signal = Counter()
    covered = set()
    for did, n, a in training(docs):
        noise.update(n)
        signal.update(a)
        covered.update((did, k) for k in a)
    freq = Counter(k for _, k in covered)
    return frozenset(
        k
        for k in signal
        if freq[k] >= min_support and signal[k] >= threshold * (1 + noise[k])
    )
