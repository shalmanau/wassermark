from itertools import product

from research.landmark214.check import exact, restrict
from research.landmark214.graph import (
    CLOSE,
    Multi,
    available,
    local_boundary,
    separated,
)
from research.landmark214.observation import code, label
from research.landmark214.walks import next_parts
from research.mixtures212.algebra import parity
from research.mixtures212.probe import Variant, materialize, project


def fixture(before, after, gaps):
    rows = []
    text = ""
    for s, t, gap in zip(before, after, gaps, strict=True):
        rows.append(dict(start=len(text), values=[dict(text=s, after=t)]))
        text += s + gap
    return dict(text=text, rows=rows), [Variant(0, 0, 0, 0)] * len(rows)


def test_both_endpoints_and_adjacent_pairs_can_miss_a_long_lock():
    before = ["«Начало.", "Середина.", "Конец."]
    after = ["Вступление.", "Далее.", "Финал.»"]
    doc, values = fixture(before, after, [" ", " ", ""])
    assert next_parts(materialize(doc, values, 0)) == before
    assert next_parts(materialize(doc, values, -1)) == after
    assert all(local_boundary(s, " ", False) for s in before + after)
    mixed = [before[0], before[1], after[2]]
    for a, b in zip(mixed, mixed[1:]):
        assert next_parts(a + " " + b) == [a, b]
    assert next_parts(materialize(doc, values, 4)) != mixed
    assert not separated(doc, values)


def test_every_accepted_boundary_pattern_on_all_eight_masks():
    before = ["Начало.", "Середина.", "Финал."]
    left = [a + "Первое." for a in CLOSE] + ["«Готово!»", "ул.", "Да. Нет?"]
    middle = ["Отчёт.", "Он. Она.", "Пример г.", "Заголовок", '"Слово."']
    right = ["Конец." + b for b in CLOSE.values()] + ["Ещё. Дальше."]
    accepted = []
    for after, gaps in product(
        product(left, middle, right),
        [(" ", " ", ""), ("\t", "\n", ""), ("\r\n", " ", "")],
    ):
        doc, values = fixture(before, after, gaps)
        accepted.append(separated(doc, values))
        if accepted[-1]:
            for mask in range(8):
                expected = [
                    t
                    for i in range(3)
                    for t in next_parts(after[i] if mask >> i & 1 else before[i])
                ]
                assert next_parts(materialize(doc, values, mask)) == expected
    assert any(accepted) and not all(accepted)


def resolved(edges):
    """Independent finite-graph oracle via reachability and propagation."""
    reach = {x: set(children) for x, children in edges.items()}
    for mid in edges:
        for x in edges:
            if mid in reach[x]:
                reach[x].update(reach[mid])
    recurrent = {x for x in edges if x in reach[x]}
    branching = {x for x in recurrent if len(edges[x]) > 1}
    colors = {}
    for x in recurrent:
        if not (reach[x] & branching):
            colors[x] = min(code(label(y)) for y in reach[x] if x in reach[y])
    for _ in edges:
        for x, children in edges.items():
            if x not in colors and all(y in colors for y in children):
                colors[x] = parity(colors[y] for y in children)
    return colors


def test_settled_on_all_three_node_graphs_with_up_to_two_ordered_children():
    nodes = ("Первое.", "Второе.", "Третье.")
    moves = [c for k in range(3) for c in product(nodes, repeat=k)]
    for choices in product(moves, repeat=3):
        edges = dict(zip(nodes, choices))
        expected = resolved(edges)
        outputs = {x: " ".join(c) for x, c in edges.items()}
        full = Multi(outputs.__getitem__, depth=3, mode="settled")
        short = Multi(outputs.__getitem__, depth=2, mode="settled")
        for x in nodes:
            assert full.start(x) == expected.get(x)
            for reader in (short, full):
                if reader.start(x) is not None:
                    assert reader.start(x) == expected[x] == reader.read(outputs[x])


def test_timeout_can_agree_on_first_edge_and_disagree_on_second():
    a, b, c = "Первое.", "Второе.", "Третье."
    edges = {a: b, b: c, c: c}
    cycle = Multi(edges.__getitem__, depth=1, mode="cycle")
    assert cycle.start(a) == cycle.start(b) == 0
    assert cycle.start(c) != cycle.start(b)
    settled = Multi(edges.__getitem__, depth=1, mode="settled")
    assert settled.start(a) is None and settled.start(b) is None


def test_rejected_branch_cycle_can_have_consistent_nonzero_labels():
    a, b, c = "Первое.", "Второе.", "Третье."
    edges = {a: " ".join((b, b, c)), b: a, c: c}
    reader = Multi(edges.__getitem__, depth=3, mode="settled")
    assert reader.start(a) is None
    z = reader.start(c)
    assert z
    proposed = {a: z, b: z, c: z}
    for x, output in edges.items():
        assert proposed[x] == parity(proposed[t] for t in next_parts(output))


def test_writer_and_fresh_reader_on_every_reachable_target_and_every_mask():
    edges = {
        "Город.": "Утро. Вечер.",
        "Село.": "Утро. Утро.",
        "Утро.": "Утро.",
        "Вечер.": "Закат.",
        "Закат.": "Вечер.",
        "Река.": "Море.",
        "Море.": "Река.",
        "Вода.": "Дождь.",
        "Дождь.": "Дождь.",
        "Роща.": "Роща.",
        "Лес.": "Сосна. Кедр.",
        "Сосна.": "Кедр.",
        "Кедр.": "Сосна.",
    }
    before = ["Город.", "Река.", "Роща."]
    doc, _ = fixture(before, [edges[s] for s in before], [" ", " ", ""])
    for i, t in enumerate(["Село.", "Вода.", "Лес."]):
        vs = doc["rows"][i]["values"]
        vs[0]["cost"] = 0
        vs.append(dict(text=t, after=edges[t], cost=i + 1))

    def fresh():
        return Multi(edges.__getitem__, depth=3, mode="settled")

    groups = restrict(doc, project(available(doc, fresh()), 4))
    assert all(len(g) == 2 and not any(v.drift for v in g) for g in groups)
    optimum = {}
    for values in product(*groups):
        target = parity(v.original for v in values)
        cost = sum(v.cost for v in values)
        optimum[target] = min(optimum.get(target, cost), cost)
    count, back = exact(groups, 4)
    assert count == len(optimum)
    for target in range(16):
        values = back(target)
        if target not in optimum:
            assert values is None
            continue
        assert sum(v.cost for v in values) == optimum[target]
        assert separated(doc, values)
        for mask in range(8):
            assert fresh().read(materialize(doc, values, mask)) % 16 == target
