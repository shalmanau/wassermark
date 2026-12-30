"""S97-J2. An English-only reader variant, leaving punctuation in place."""
import re

from wassermark.abstract_code import _ABBR


STOP = re.compile(r"""[.?!…]+(?:\s*["»”’'])?(?=\s+["«“'‘(]?[А-ЯЁA-Z0-9]|$)""")


def quoted(text):
    text = ' '.join(text.split())
    parts = []
    start = 0
    for m in STOP.finditer(text):
        piece = text[start:m.end()].strip()
        if m.end() < len(text) and _ABBR.search(piece):
            continue
        parts.append(piece)
        start = m.end()
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts
