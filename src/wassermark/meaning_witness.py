"""Conservative end-to-end stability certificates for a single lexical edit."""

from __future__ import annotations

from dataclasses import dataclass

from .meaning_channel import CHECKS, GROUP_BITS, Found, Protected, admissible, recover
from .meaning_message import pack
from .meaning_rank import RULES
from .meaning_text import _pieces


def rivals(p):
    """Groups that could cause a direct P read to outrank a surviving N read.

    Enumerate *all* changes to one group symbol, even ones that cannot
    arise from changing a word. The correction lookup has disjoint keys,
    so there is no quadratic search over pairs of changed groups.
    """
    pr = Protected(p)
    layer = pr.layer
    v = pr.value()
    guard = CHECKS["P"]
    tag = (1 << guard) - 1
    mask = (1 << layer.r) - 1
    columns = [
        [layer.column(i, x) for x in range(1, 1 << GROUP_BITS)] for i in range(p.n)
    ]
    repairs = {0: 0}
    for group in columns:
        for c in group:
            repairs[c & mask] = c
    denied = set()
    for i, group in enumerate(columns):
        for c in group:
            after = v ^ c
            repair = repairs.get(after & mask)
            if repair is None:
                continue
            corrected = (after ^ repair) >> layer.r
            if (
                not corrected & tag
                and admissible(corrected >> guard, p.n, guard) is not None
            ):
                denied.add(i)
                break
    return frozenset(denied)


@dataclass(frozen=True)
class Bound:
    groups: int
    excluded: int
    deletions: int
    substitutions: int
    same_deletions: int
    same_substitutions: int
    delete: float | None
    replace: float | None
    insert: float | None


def certify(text):
    """The advertised bound includes a competing, higher-priority P reader.

    Draw an alphabetic occurrence uniformly, then another occurrence of
    a different form from this text. Insert immediately before the first
    or replace it. A deletion that drops a whole group counts as a failure.
    Work on the induced word stream, with no change in separators elsewhere.
    """
    from .meaning_resilience import local

    record = recover(text)
    if not isinstance(record, Found) or record.method != "N":
        return
    p = _pieces(text)
    if p.n > 1024:
        return
    denied = rivals(p)
    proof = local(text, RULES, include_singletons=True, excluded_groups=denied)
    threshold = 5 * (CHECKS["N"] + pack(record.message)[1])
    safe_delete = len(p.tokens) > threshold
    return Bound(
        p.n,
        len(denied),
        proof.total[0],
        proof.total[1],
        proof.same[0] if safe_delete else 0,
        proof.same[1],
        proof.rates[0] if safe_delete else 0.0,
        proof.rates[1],
        proof.rates[2],
    )
