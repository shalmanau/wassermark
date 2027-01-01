"""Small independent implementation for the single-format S213 reader ZIP."""

from hashlib import shake_128
from itertools import combinations
import re
import sys
import unicodedata


def colours(text, public, features):
    allowed = frozenset(public["events"])
    mask = len(public["columns"]) - 1
    separators = re.compile(public["separators"])

    def link(left, right):
        v = 0
        for gate, detail in features(left, right):
            if gate in allowed:
                chunk = (gate + "\0" + detail).encode()
                # Only the low seven bits of the public observation are used.
                v ^= shake_128(public["prefix"] + chunk).digest(1)[0]
        return v & mask

    previous = ""
    end = charge = 0
    for hit in re.finditer(public["words"], text):
        if previous and separators.search(text, end, hit.start()):
            yield charge ^ link(previous, "")
            previous = ""
            charge = 0
        word = unicodedata.normalize("NFC", hit[0]).casefold().replace("ё", "е")
        charge ^= link(previous, word)
        previous = word
        end = hit.end()
    if previous:
        yield charge ^ link(previous, "")


def decode(value, public):
    """Enumerate possible errors directly, with no syndrome lookup tables."""
    for size, mask in enumerate(public["masks"]):
        for changed in combinations(public["columns"][1:], size):
            candidate = value
            for column in changed:
                candidate ^= column
            if not candidate & mask:
                data = (candidate >> public["checks"]) & 0xFFFF
                return format(data, "04x"), size


def read16(text, public, features):
    seen = False
    value = public["shift"]
    for x in colours(text, public, features):
        seen = True
        value ^= public["columns"][x]
    if seen:
        return decode(value, public)


def main():
    # The builder embeds exactly one public code and the fixed feature rules.
    from profile213 import PUBLIC, features

    try:
        text = sys.stdin.buffer.read().decode("utf-8-sig")
    except UnicodeError:
        sys.exit("Ожидается текст UTF-8.")
    result = read16(text, PUBLIC, features)
    if result is None:
        sys.exit("Подтверждённое сообщение не найдено.")
    print(result[0])


if __name__ == "__main__":
    main()
