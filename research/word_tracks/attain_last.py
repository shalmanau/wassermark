"""Independent finite witnesses for the last-transition numerical upper bound.

The probes here are lexical strings, often not dictionary words. They test a
universal statement only. A negative search result gives no impossibility claim.
"""
from functools import lru_cache
from string import ascii_lowercase

import numpy as np

from wassermark.word_tracks import tail
from wassermark.word_track_profile import PROBES
from wassermark.wordcode import words


RUSSIAN = "".join(chr(i) for i in range(ord("а"), ord("я") + 1))
ALPHABETS = (RUSSIAN, ascii_lowercase)


def sequence(rng, alphabet, size):
    return "".join(alphabet[i] for i in rng.integers(len(alphabet), size=size))


@lru_cache(maxsize=1)
def additional():
    rng = np.random.default_rng(636887)
    return tuple(sequence(rng, ALPHABETS[i % 2], int(rng.integers(3, 17)))
                 for i in range(1024))


def suffixes():
    rng = np.random.default_rng(636889)
    return {abc: tuple(sequence(rng, abc, 160) for _ in range(2))
            for abc in ALPHABETS}


def attain_last(reader, text, band, extra=()):
    """Try to attain the global analytic upper endpoint with one actual edit.

    Return the improved lower bound and counts. Stop once equality is
    proved. For the last-transition rule length has no effect on any row
    except the last address of the inserted/replaced word.
    """
    if not reader.rim or reader.cap != 1:
        raise ValueError("This argument is specific to rim1")
    goal, best = band.upper, band.lower
    counts = dict(sites=0, rows=0, words=0, equal=best == goal)
    if best == goal:
        return best, counts

    seq = words(text)
    bank = {}
    for word in dict.fromkeys((*seq, *PROBES, *extra)):
        _, (x,) = reader.rows("a " + word)
        bank.setdefault(x.head, []).append(word)
    tails = suffixes()
    points = {}
    cuts = [(kind, site) for kind in ("substitution", "insertion")
            for site in getattr(band, kind) if site.upper == goal]
    if not cuts:
        raise ArithmeticError("Deletion should be exact")

    for kind, site in cuts:
        idx = site.index
        if not idx:
            raise ArithmeticError("The first lexical position is exact")
        counts["sites"] += 1
        left = seq[:idx]
        right = seq[idx + int(kind == "substitution"):]
        for h, stems in bank.items():
            body = left + [stems[0]] + right
            w, tracks = reader.rows(" ".join(body))
            row = tracks[idx - 1]
            if row.head != h:
                raise ArithmeticError("The tokenization of the word changed")
            counts["rows"] += 1
            if row.target is None:
                # The last word has no outgoing signal. The probe stems
                # were already tested in the finite family.
                continue
            score = sum(reader.score(r) for i, r in enumerate(tracks) if i != idx - 1)
            relaxed = tail(w - 2, score, reader.scale)
            if relaxed > goal:
                raise ArithmeticError(("relaxation", relaxed, goal))
            if relaxed != goal:
                continue
            seen = set()
            for stem in stems:
                abc = RUSSIAN if stem[0] in RUSSIAN else ascii_lowercase
                for suffix in tails[abc]:
                    for length in range(1, len(suffix) + 1):
                        candidate = stem + suffix[:length]
                        if candidate not in points:
                            _, (new,) = reader.rows("a " + candidate)
                            points[candidate] = (new.head, new.edge)
                        g, d = points[candidate]
                        if g != h or d in seen:
                            continue
                        seen.add(d)
                        counts["words"] += 1
                        z = reader.point(row, 0, d, row.target)
                        p = tail(w - 2, score + z, reader.scale)
                        if p > best:
                            actual = reader.detect(" ".join(left + [candidate] + right))
                            if p != actual:
                                raise ArithmeticError((p, actual))
                            best = actual
                            if best == goal:
                                counts["equal"] = True
                                return best, counts
    return best, counts
