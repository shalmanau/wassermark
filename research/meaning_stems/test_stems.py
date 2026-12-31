"""Small tests independent of the corpus, plus checks on the saved summaries."""

from itertools import combinations
import math
import unittest

from wassermark.meaning_bag import Bag
from wassermark.meaning_text import Edit, apply, words

from .channel import MODES, MorphBag, Morphology, basis, envelope
from .measure import HERE, read_json, summarize
from .sensitivity import REFERENCE, SubsetMorphology, ceiling, noise_by_mask, possible


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.morph = Morphology()

    def test_inflection(self):
        before, after = "В новых городах", "В новом городе"
        self.assertEqual(MorphBag(2, "word", self.morph).noise(before, after)["parity"], 4)
        self.assertEqual(MorphBag(2, "lemma", self.morph).noise(before, after),
                         {"parity": 0, "flips": 0})
        tokens = words("В новом городе 2026 г. TEST")
        self.assertEqual(tuple(self.morph.transform(tokens[:3], "nominal")), ("новый", "город"))
        self.assertEqual(tuple(self.morph.transform(tokens[-1:], "lemma")), ("test",))
        self.assertFalse(tuple(self.morph.transform(tokens[-1:], "noun")))

    def test_repetition_and_s134_control(self):
        text = "Ёлка, елка. Город город город. Ёж!"
        for radius in (2, 6):
            control = MorphBag(radius, "word", self.morph)
            self.assertEqual(control.odd(text), {"город", "еж"})
            self.assertEqual(control.bits(words(text)), Bag(radius).bits(words(text)))
            for mode in MODES:
                codec = MorphBag(radius, mode, self.morph)
                self.assertEqual(codec.noise(text, "Еж город"), {"parity": 0, "flips": 0})

    def test_composition_and_ceiling(self):
        source = "Дом и город"
        edits = [Edit(0, 3, "Дома"), Edit(0, 3, "Школа"), Edit(0, 3, "Школа"),
                 Edit(0, 5, "Река или"), Edit(4, 5, "либо"), Edit(6, 11, "столица")]
        for mode in MODES:
            codec = MorphBag(2, mode, self.morph)
            bound = envelope(codec, source, edits)
            parity_sets = set()
            for size in range(len(edits) + 1):
                for group in combinations(edits, size):
                    if any(a.end > b.start for a, b in zip(group, group[1:])):
                        continue
                    final = apply(source, group)
                    parity = codec.odd(source)
                    for e in group:
                        parity ^= codec.odd(source[e.start:e.end]) ^ codec.odd(e.text)
                    self.assertEqual(parity, codec.odd(final))
                    parity_sets.add(frozenset(parity))
            self.assertLessEqual(math.log2(len(parity_sets)), bound["ceiling"] + 0.00051)
            self.assertLess(bound["unique"], len(edits))
        # Two independent positions have the same possible change in parity.
        repeated = envelope(MorphBag(2, "word", self.morph), "Дом дом",
                            [Edit(0, 3, "сад"), Edit(4, 7, "сад")])
        self.assertEqual((repeated["paths"], repeated["rank"], repeated["ceiling"]), (2, 1, 1))

    def test_mask_correspondence(self):
        sample = words("Отправившись в новый город, мы быстро нашли станцию в 12 часов. OK")
        subsets = SubsetMorphology()
        for mask, mode in REFERENCE.items():
            self.assertEqual(tuple(self.morph.transform(sample, mode)),
                             tuple(subsets.transform(sample, mask)))

    def test_subset_sums_against_direct_reader(self):
        source = "Дом и город"
        after = "Города быстро растут, и мы уже видим 2 новых дома."
        edits = [Edit(0, 3, "мост"), Edit(0, 3, "дома"), Edit(6, 11, "столица")]
        parser = SubsetMorphology()
        layers = [MorphBag(2, 1 << i, parser) for i in range(8)]
        reach = list(possible(layers, source, edits, "h"))
        changes = list(noise_by_mask(layers, source, after))
        direct = MorphBag(2, 0, parser)
        for mask in range(256):
            direct.mode = mask
            self.assertEqual(direct.noise(source, after), changes[mask])
            _, target, choices, _ = direct.problem(source, edits, "h")
            self.assertEqual(not basis(choices).reduce(target)[0], reach[mask])


class Reporting(unittest.TestCase):
    def test_summary_from_rows(self):
        data = read_json(HERE / "result.json")
        self.assertEqual(data["summary"], summarize(data["clean_writes"], data["old_pairs"]))
        self.assertEqual(len(data["clean_writes"]), 18)
        self.assertEqual(sum(not p.get("refused") for p in data["old_pairs"]), 35)

    def test_mask_ceiling(self):
        data = read_json(HERE / "sensitivity.json")
        for group in data.values():
            rows = group["rows"]
            self.assertEqual([r["mask"] for r in rows], list(range(1, 256)))
            for method, fields in group["summary"].items():
                for field, summary in fields.items():
                    self.assertEqual(summary, ceiling(rows, method, field))
            for row in rows:
                for matched in row["matches"].values():
                    self.assertLessEqual(set(matched["parity"]), set(matched["flips"]))
                    self.assertLessEqual(set(matched["flips"]), set(row["in_span"]))


if __name__ == "__main__":
    unittest.main()
