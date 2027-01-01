from itertools import product
import json
from pathlib import Path
from random import Random

from research.landmark214.observation import code, label
from research.landmark214.walks import next_parts
from research.mixtures212.probe import Variant
from .routes import INF, omit, parts, read, shadow, solve


def test_line_dp_and_traceback_against_direct_paths():
    rng = Random(219)
    bits = 4
    for _ in range(50):
        ranges, groups = [], []
        for i in range(4):
            start = len(groups)
            for _ in range(rng.randint(1, 2)):
                group = [
                    Variant(j, rng.randrange(256), 0, j)
                    for j in range(rng.randint(1, 3))
                ]
                if rng.randrange(4) == 0:
                    group.pop(0)
                groups.append(group)
            ranges.append((start, len(groups)))
        direct = {}

        def walk(i, x, edits):
            if i == len(ranges):
                key = x % 16
                direct[key] = min(edits, direct.get(key, INF))
                return
            a, b = ranges[i]
            if omit(i, x >> bits):
                walk(i + 1, x, edits)
                return
            for choices in product(*groups[a:b]):
                u = x
                for v in choices:
                    u ^= v.original
                walk(i + 1, u, edits + sum(v.j != 0 for v in choices))

        walk(0, 0, 0)
        solved = solve(groups, ranges, bits)
        assert solved.reached == len(direct)
        for t in range(16):
            assert solved.costs[t] == direct.get(t, INF)
            selected = solved.back(t)
            if t not in direct:
                assert selected is None
                continue
            chosen, skipped = selected
            x = 0
            for i, (a, b) in enumerate(ranges):
                assert omit(i, x >> bits) == (i in skipped)
                if i in skipped:
                    assert not any(v.j for v in chosen[a:b])
                else:
                    for j in range(a, b):
                        assert chosen[j] in groups[j]
                        x ^= chosen[j].original
            assert x % 16 == t


def test_terminal_quote_uses_raw_text_and_newlines_reset():
    source = 'Начало." Середина. Конец."'
    assert len(next_parts(source)) == 2
    assert parts(source) == ['Начало."', "Середина.", 'Конец."']
    matched = '"Первая. Вторая." Финал.'
    assert shadow(matched) == matched
    assert parts(matched) == next_parts(matched)
    seen = []

    def identity(s):
        seen.append(s)
        return s

    read(source, identity, 8)
    assert seen == parts(source)


def test_no_query_for_a_skipped_merged_sentence():
    header = next(
        s
        for s in (f"Абзац {i}." for i in range(1024))
        if omit(1, (code(label(s)) >> 8) & 15)
    )
    memo = {header: header}
    for left, right in product(["Начало.", "Начало"], ["Далее.", "Потом."]):
        text = f"  {header}\r\n\n {left} {right}"
        result, skip, calls = read(text, memo.__getitem__, 8)
        assert (result, skip, calls) == (code(label(header)) % 256, [1], 1)


def test_fixed_results():
    here = Path(__file__).parent
    for name, start, successes, full in (
        ("dev", 0, [10, 6, 7], [8, 4, 4]),
        ("check", 10, [9, 9, 9], [9, 9, 9]),
    ):
        rows = json.loads((here / f"{name}.json").read_bytes())
        assert [r["index"] for r in rows] == list(range(start, start + 10))
        for k, (width, j) in enumerate(((8, 0), (16, 0), (16, 1))):
            tests = [r["widths"][str(width)]["tests"][j] for r in rows]
            assert sum(t["present"] for t in tests) == successes[k]
            assert (
                sum(t["reachable"] == 1 << (width - t["guard"]) for t in tests)
                == full[k]
            )
            for r, t in zip(rows, tests):
                if t["present"]:
                    assert len(t["calls"]) == 10
                    assert t["edits"] == sum(j != 0 for j in t["choices"])
                    assert all(
                        f["line"] in t["skipped"]
                        for f in r["widths"][str(width)]["blocked"]
                    )
                if start:
                    assert t["present"] == (r["index"] != 11)
