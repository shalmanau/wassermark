"""One more deletion after arbitrary choices from a deterministic channel."""

from research.landmark214.graph import Multi, separated, available
from research.landmark214.check import restrict
from research.landmark214.walks import next_parts
from research.mixtures212.probe import project, write, materialize
from research.mixtures212.voices import entries
from wassermark.meaning_spread import mul

K = 5
Q = 1 << K
MASK = (1 << (2 * K)) - 1


def column(x):
    v = 1
    answer = 0
    j = 0
    for exponent in range(1, 16):
        v = mul(v, x, K)
        if exponent in (1, 3, 5, 7, 11, 15):
            answer |= v << (j * K)
            j += 1
    return answer


LABELS = tuple(column(x) for x in range(Q))
SHIFT = 0x5C9175B
ERRORS = {0: 0}
for x in range(1, Q):
    for y in range(x):
        d = LABELS[x] ^ LABELS[y]
        assert d & MASK not in ERRORS
        ERRORS[d & MASK] = d


def marker(h):
    return LABELS[h % Q]


def admissible(v):
    return v is not None and ERRORS.get(v & MASK) == v


def decode(raw, bits=8, guard=0):
    if raw is None:
        return
    v = raw ^ SHIFT
    e = ERRORS.get(v & MASK)
    if e is None:
        return
    fixed = (v ^ e) >> (2 * K)
    if fixed % (1 << guard):
        return
    return (fixed >> guard) % (1 << bits)


def compatible(doc, reader):
    source = available(doc, reader)
    groups = []
    for group, (vs, _, _) in zip(source, entries(doc), strict=True):
        keep = []
        for choice in group:
            v = vs[choice.j]
            if choice.drift or not all(
                admissible(reader.start(s))
                for k in ("text", "after")
                for s in next_parts(v[k])
            ):
                continue
            keep.append(choice)
        groups.append(keep)
    return restrict(doc, groups)


def send(doc, F, payload, bits=8, guard=0):
    reader = Multi(F, 9, "cycle", emit=marker)
    groups = compatible(doc, reader)
    width = bits + guard + 2 * K
    if bits < 1 or guard < 0 or width > 30 or not 0 <= payload < 1 << bits:
        raise ValueError("invalid outer dimensions")
    target = (SHIFT ^ (payload << (2 * K + guard))) % (1 << width)
    v = write(project(groups, width), target, width, False)
    if not v or not separated(doc, v):
        return
    text = materialize(doc, v, 0)
    if decode(reader.read(text), bits, guard) != payload:
        raise AssertionError("failed direct read")
    return v, reader
