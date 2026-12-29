"""S64c+. One public role order and a transparent account of corrected tapes.

The display is a list of possible minimum edits to the *symbol streams*.
Positions are one-based within a role. No precise source-word claim is made.
"""
from __future__ import annotations

from dataclasses import replace

from . import code as c
from . import order
from . import panel

PANEL = (0, 1, 2)
TRAIL_RU = (1, 0, 2)
TRAIL_EN = (0, 2, 1)


def orientation(roles: tuple[int, ...], script: int) -> tuple[int, int, int]:
    """script is the number of Cyrillic minus Latin recognized words."""
    sign = sum((0, 1, -1)[(b-a) % 3] for a, b in zip(roles, roles[1:]))
    if sign >= 0:
        return PANEL
    return TRAIL_RU if script > 0 else TRAIL_EN


def plan(roles: tuple[int, ...], tapes: c.Bundle, script: int) -> order.Plan:
    """Permute axes only for alignment, never for the numbering of payloads."""
    if len(tapes) != 3 or not any(abs(len(t)-c.N) == 2 for t in tapes):
        return order.plan(roles, tapes)
    perm = orientation(roles, script)
    if perm == PANEL:
        return order.plan(roles, tapes)
    aligned = order.plan(tuple(perm.index(a) for a in roles), tuple(tapes[a] for a in perm))
    special = None if aligned.special is None else perm[aligned.special]
    return replace(aligned, tapes=tapes, special=special)


def public(text: str) -> order.Plan:
    tapes = ([], [], [])
    roles = []
    script = 0
    for hit in panel.find(text):
        tapes[hit.role].append(hit.symbol)
        if len(tapes[hit.role]) > c.N+2:
            raise c.Refusal("Слишком много упоминаний одной роли")
        roles.append(hit.role)
        letter = text[hit.start].casefold()
        script += int("а" <= letter <= "я" or letter == "ё")-int("a" <= letter <= "z")
    return plan(tuple(roles), tuple(tuple(x) for x in tapes), script)


def _paths(observed, expected):
    m, n = len(observed), len(expected)
    if not c.N-2 <= m <= c.N+2 or n != c.N:
        raise c.Refusal("Длина наблюдения или исходной ленты вне диапазона")
    for row in (observed, expected):
        if any(type(x) is not int or not 0 <= x < c.Q for x in row):
            raise c.Refusal("Неизвестный символ")
    # Distances between suffixes. Enumerate optimal paths only after the cap.
    cost = [[0]*(n+1) for _ in range(m+1)]
    for i in reversed(range(m+1)):
        for j in reversed(range(n+1)):
            if i == m or j == n:
                cost[i][j] = m-i+n-j
            else:
                cost[i][j] = min(
                    1+cost[i+1][j], 1+cost[i][j+1],
                    cost[i+1][j+1]+int(observed[i] != expected[j]),
                )
    distance = cost[0][0]
    if distance > 2:
        raise c.Refusal("Для отображения поддерживаются до двух операций в каждой роли")

    def walks(i, j, path):
        if i == m and j == n:
            yield path
            return
        here = cost[i][j]
        if i < m and j < n:
            change = observed[i] != expected[j]
            if cost[i+1][j+1]+int(change) == here:
                if change:
                    step = dict(kind="replace", observed_at=i+1, expected_at=j+1,
                                observed=observed[i], expected=expected[j])
                    yield from walks(i+1, j+1, path+[step])
                else:
                    yield from walks(i+1, j+1, path)
        if i < m and 1+cost[i+1][j] == here:
            step = dict(kind="extra", observed_at=i+1, expected_at=None,
                        observed=observed[i], expected=None)
            yield from walks(i+1, j, path+[step])
        if j < n and 1+cost[i][j+1] == here:
            step = dict(kind="missing", observed_at=None, expected_at=j+1,
                        observed=None, expected=expected[j])
            yield from walks(i, j+1, path+[step])

    alternatives = list(walks(0, 0, []))
    return dict(distance=distance, ways=len(alternatives),
                uncertain=len(alternatives) > 1, alternatives=alternatives)


def differences(observed: c.Bundle, expected: c.Bundle) -> list[dict]:
    """Call after a valid reading, with plan.tapes and book.write(raw).

    For each of the three roles return all shortest Levenshtein alignments.
    The two positions refer to the unchanged arrays passed in. In particular
    they are not instructions to apply successive edits at shifting indices.
    A perfect match has one alignment, the empty edit path [[]].
    """
    if len(observed) != 3 or len(expected) != 3:
        raise c.Refusal("Нужны три роли")
    return [_paths(a, b) for a, b in zip(observed, expected)]

