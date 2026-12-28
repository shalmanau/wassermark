"""Small deterministic tests for S1d (no model, corpus or private key required)."""

from __future__ import annotations

from itertools import permutations
from math import comb
import unittest

import numpy as np

from wassermark.live_mark import MarkError, canonical_item
from .recase import VIEWS, letters, restored
from .recase_experiment import Surface, contrast, reduced
from .recase_report import factors, summarize
from .recase_data import CONFIRM, HELD


class RecasingTests(unittest.TestCase):
    def test_from_words_alone(self):
        for text in ("DIE Blume und der Baum.", "die BLUME 2 und der baum", "Die Blume und der Baum!"):
            nouns = {"blume", "baum"}
            self.assertEqual(restored(text, "FPN", nouns), "Die Blume und der Baum.")
            self.assertEqual(restored(text, "N", nouns), "die Blume und der Baum")
            self.assertEqual(restored(text, "FP", nouns), "Die blume und der baum.")
            self.assertEqual(restored(text, "PN", nouns), "die Blume und der Baum.")
            for view in VIEWS:
                self.assertEqual(letters(text), canonical_item(restored(text, view, nouns)))
        self.assertEqual(restored("Blume am Baum", "N", {"baum", "blume"}), "blume am Baum")
        # A tie, or a majority of English function words, suppresses the noun map.
        self.assertEqual(restored("The Baum und I", "N", {"baum"}), "the baum und i")
        self.assertEqual(restored("The Blume is a Baum", "N", {"baum"}), "the blume is a baum")
        with self.assertRaises(MarkError):
            restored("95 — 123.", "FPN", nouns)

    def test_slots(self):
        keep = np.array([0, 3, 5, 6])
        order = np.array([5, 6, 3, 4, 2, 0, 1])
        np.testing.assert_array_equal(reduced(order, keep), [2, 3, 1, 0])

    def test_exact_assignments(self):
        rng = np.random.default_rng(3291)
        for n in (9, 12):
            text = np.array(["Item " + chr(97+i) for i in range(n)])
            x = rng.standard_normal((n, 64)).astype("f")
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            np.testing.assert_allclose(contrast(x, x), [1., 1.], atol=1e-10)
            np.testing.assert_allclose(contrast(x, -x), [-1., -1.], atol=1e-10)
            book = rng.standard_normal((17, 6, 64))
            for raw in (False, True):
                surface = Surface(x, text, raw)
                table = surface.bind(book)
                for order in [rng.permutation(n), *table.orders]:
                    surface.verify(book, table, order)

    def test_transfer_identity(self):
        # Exhaustive check of E[A V U.T Pi.T D] for dense cross terms,
        # without assuming V U.T diagonal or centering the output matrix.
        rng = np.random.default_rng(32809)
        n = 5
        d = rng.normal(size=(n, 6))
        d -= d.mean(axis=0)
        for keep in ([1, 3], [0, 1, 4], [0, 2, 3, 4], list(range(n))):
            m = len(keep)
            p = np.array([[comb(j, t)*comb(n-1-j, m-1-t)/comb(n, m)
                           for j in range(n)] for t in range(m)])
            cross = rng.normal(size=(m, n))
            h = np.eye(m) - np.ones((m, m))/m
            r = np.trace(h @ cross[:, keep])/(m-1)
            outcomes = []
            for assignment in permutations(range(n)):
                incoming = np.argsort(assignment)
                a = np.argsort(incoming[keep])
                outcomes.append(cross[a] @ d[incoming])
            np.testing.assert_allclose(np.mean(outcomes, axis=0), r*p @ d, atol=1e-12, rtol=0)

    def test_group_axis_and_factors(self):
        v = {view: np.full(12, float("N" in view)) for view in VIEWS}
        means, pairs = factors(v)
        np.testing.assert_array_equal(means["N"], 1.)
        np.testing.assert_array_equal(means["P"], 0.)
        np.testing.assert_array_equal(means["F"], 0.)
        self.assertEqual(len(pairs), 12)
        y = np.full((HELD, 3, 1, len(CONFIRM), 2, 2, 2), 17, dtype="i1")
        truth = (np.arange(HELD) % 17)[:, None]
        y[::2, 0, 0, 2, 1, 1, 0] = truth[::2, 0]
        record = {"run": {"stage": "deu", "modes": list(CONFIRM)}, "metrics": {}}
        data = summarize(record, truth, y)
        np.testing.assert_array_equal(data["de_delete"]["FPN"], np.arange(HELD) % 2 == 0)
        self.assertEqual(record["metrics"]["2027"]["0.01"]["de_delete"]["FPN"]["joint"], .5)


if __name__ == "__main__":
    unittest.main()
