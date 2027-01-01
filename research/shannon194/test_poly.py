"""Small independent checks on the claims in README.md."""
from itertools import combinations, product
import json
import unittest

from . import example, poly


def masks_hit(subset, edges):
    return all(set(subset).intersection(e) for e in edges)


class Polychromatic(unittest.TestCase):
    def test_tight_cover_cost(self):
        vs, table = poly.triangle(2)
        edges = tuple(table.values())
        # No transversal with <=2 points. Every minimum one has a private edge
        # at each point, so all Cartesian combinations are forced by some mask.
        self.assertFalse(any(masks_hit(x, edges) for x in combinations(range(9), 2)))
        covers = [x for x in combinations(range(9), 3) if masks_hit(x, edges)]
        self.assertEqual(len(covers), 6)
        for cover in covers:
            for i in cover:
                self.assertTrue(any(set(cover).intersection(e) == {i} for e in edges))
        # Radius-one neighbourhood of the product of a minimum cover.
        for cover in covers:
            count = 0
            for y in product(range(len(vs)), repeat=3):
                count += any(sum(a != b for a, b in zip(x, y)) <= 1
                             for x in product(cover, repeat=3))
            self.assertEqual(count, 7 * 9**2 // 3)

    def test_three_colors(self):
        out = poly.exhaustive()
        self.assertEqual(out['polychromatic_partitions'][2], {1: 1, 2: 78, 3: 2, 4: 0})
        self.assertEqual(out['one_group_corruption'], 3**6 * 3 * 24)
        self.assertEqual(out['accepted_uniform_words'], 567)

    def test_brute_article(self):
        content = json.loads((example.HERE / 'edits.json').read_text(encoding='utf8'))
        text = example.prefix(example.ARTICLE.read_text(encoding='utf8'), 250)
        p = poly._pieces(text)
        rows = poly.options(p, [poly.Edit(**e) for e in content['edits']])
        self.assertEqual(sum(map(len, rows)), 9)
        for i, row in enumerate(rows):
            options = []
            for flags in product((False, True), repeat=len(row)):
                chosen = [o for flag, o in zip(flags, row) if flag]
                chosen.sort(key=lambda o: o.lo)
                if any(a.hi > b.lo for a, b in zip(chosen, chosen[1:])):
                    continue
                actual = poly.apply(text, [o.edit for o in chosen])
                values = poly.totals(poly._pieces(actual), 3)
                base = poly.totals(p, 3)
                self.assertEqual(values[i] - base[i], sum(o.delta for o in chosen))
                self.assertTrue(all(values[j] == base[j] for j in range(3) if j != i))
                options.append((values[i], sum(o.edit.cost for o in chosen)))
            for q in poly.PRIMES:
                paths, cert = poly.solve(row, q, base[i])
                self.assertEqual(set(paths), {v % q for v, _ in options})
                for k, path in paths.items():
                    self.assertAlmostEqual(path.cost, min(c for v, c in options if v % q == k))
                self.assertGreaterEqual(len(paths), min(q, cert + 1))

    def test_conflicts_and_duplicates(self):
        e = poly.Edit(1, 2, 'один')
        f = poly.Edit(3, 5, 'два')
        g = poly.Edit(1, 4, 'три')
        row = [poly.Option(0, 3, 2, e), poly.Option(3, 5, 1, f),
               poly.Option(0, 3, 1, e), poly.Option(0, 3, 1, e),
               poly.Option(1, 5, 5, g)]
        paths, capacity = poly.solve(row, prime=7)
        self.assertEqual(set(paths), {0, 1, 2, 3, 5})
        self.assertEqual(capacity, 3)


if __name__ == '__main__':
    unittest.main()
