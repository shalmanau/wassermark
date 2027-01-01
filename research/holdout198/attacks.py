"""Preregistered independent challenges on the resulting prose."""

from __future__ import annotations

from collections import defaultdict
from random import Random
import re

from wassermark.meaning_text import _pieces


def position(text, did):
    p = _pieces(text)
    by_group = defaultdict(list)
    for i, g in enumerate(p.groups):
        by_group[g].append(i)
    choices = [
        i
        for i, (a, b) in enumerate(zip(p.starts, p.ends))
        if i not in (0, len(p.starts) - 1)
        and len(by_group[p.groups[i]]) > 1
        and re.fullmatch("[а-яё]{4,}", text[a:b])
    ]
    if choices:
        j = Random(198000 + int(did)).choice(choices)
    else:
        longest = max(by_group.values(), key=len)
        j = longest[len(longest) // 2]
    return p, j, by_group[p.groups[j]]


def local(text, did):
    p, j, which = position(text, did)
    a, b = p.starts[j], p.ends[j]
    change = "пример" if p.tokens[j] != "пример" else "случай"
    # Keep one original separator at the join and avoid joining adjacent words.
    start = p.starts[which[0]]
    end = p.starts[which[-1] + 1] if which[-1] + 1 < len(p.tokens) else len(text)
    return dict(
        word=text[:a] + change + text[b:],
        drop=text[:a] + text[b:],
        group=text[:start] + text[end:],
    )
