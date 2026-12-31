"""Small independent checks for S143. No corpus or external model needed."""

from fractions import Fraction
from itertools import combinations
import json
from random import Random
import unittest
from unittest.mock import patch

from wassermark.meaning_bag import Reading
from wassermark.meaning_protocol import Conflict
from wassermark.meaning_provider import proposals
from wassermark.meaning_select import Choice
from wassermark.meaning_sparse import Found

from .channel import Hex, span
from .search import compatible


class Numbers(unittest.TestCase):
    def test_all_error_patterns(self):
        for length in (127, 248):
            codec = Hex(length)
            check = (1 << codec.check) - 1
            signatures = set()
            for weight in range(3):
                for indices in combinations(range(length), weight):
                    error = sum(1 << i for i in indices)
                    label = codec.project(error) & check
                    self.assertNotIn(label, signatures)
                    signatures.add(label)
                    self.assertEqual(codec.raw(error), Reading("0" * 16, weight))
                    if length == 127:
                        self.assertEqual(codec.correct(codec.mask ^ error), (codec.mask, weight))
            self.assertLessEqual(len(signatures) / (1 << codec.payload_start), 1 / 65536)

    def test_full_range(self):
        rng = Random(143)
        for length in (127, 248):
            codec = Hex(length)
            system = span(codec.system)
            self.assertEqual(system.rank, codec.width)
            for x in [0, 1, (1 << 64) - 1, *(rng.getrandbits(64) for _ in range(64))]:
                rem, encoded = system.reduce(x << codec.payload_start)
                self.assertEqual(rem, 0)
                self.assertEqual(codec.raw(encoded), Reading(f"{x:016x}", 0))
                damaged = encoded ^ 1 ^ (1 << (length - 1))
                self.assertEqual(codec.raw(damaged), Reading(f"{x:016x}", 2))
            _, wrong_tag = system.reduce(1 << codec.check)
            self.assertIsNone(codec.raw(wrong_tag))

    def test_reject_other_formats(self):
        codec = Hex(127)
        for value in [None, 123, "", "0" * 15, "0" * 17, "F" * 16, "0" * 15 + "g",
                      "0" * 16 + "\n", "０" * 16, "а" * 16]:
            with self.assertRaises(ValueError):
                codec.problem("Текст", [], value)

    def test_text_read_without_source(self):
        text = " ".join(f"слово{i}" for i in range(210))
        items = [dict(old=f"слово{i}", new=f"выражение{i}") for i in range(210)]
        bank = proposals(text, json.dumps(items, ensure_ascii=False).encode())
        number = "0000000000000001"
        writer, reader = Hex(127), Hex(127)
        packet = writer.guarded_write(bank, number)
        self.assertIsNotNone(packet)
        tokens = packet.text.split()
        self.assertEqual(reader.read(", ".join(reversed(tokens))), Reading(number, 0))
        for index in range(len(tokens)):
            damaged = tokens.copy()
            damaged[index] = "новое"
            self.assertEqual(reader.read(" ".join(damaged)).message, number)
        with patch("research.meaning_hex.channel.read", return_value=Found("other", "A")):
            self.assertIsInstance(reader.combined(packet.text), Conflict)
        with patch("research.meaning_hex.channel.read", return_value=Found("x", "C")):
            self.assertEqual(reader.combined(packet.text), Found(number, "H1"))


def exhaustive(choices, target):
    best = None
    for mask in range(1 << len(choices)):
        indices = sorted((i for i in range(len(choices)) if mask & (1 << i)),
                         key=lambda i: choices[i].start)
        value, end, price = 0, -1, 0
        for i in indices:
            edge = choices[i]
            if edge.start < end:
                break
            value ^= edge.delta
            end = edge.end
            price += Fraction(edge.cost)
        else:
            if value == target:
                candidate = price, len(indices), mask, tuple(sorted(indices))
                if best is None or candidate < best:
                    best = candidate
    return None if best is None else best[-1]


class Search(unittest.TestCase):
    def test_random_small_cases(self):
        rng = Random(83143)
        for _ in range(120):
            width = rng.randrange(1, 8)
            choices = []
            for j in range(rng.randrange(1, 12)):
                start = rng.randrange(12)
                choices.append(Choice(start, start + rng.randrange(1, 5), rng.randrange(1 << width),
                                      rng.choice([1, 1.2, 1.8, 2])))
            target = rng.randrange(1 << width)
            info, answer = compatible(choices, target, width)
            self.assertTrue(info["complete"])
            self.assertEqual(answer, exhaustive(choices, target))

    def test_stops_are_not_proofs(self):
        choices = [Choice(i, i + 1, 1, 1) for i in range(32)]
        info, result = compatible(choices, 1, 1)
        self.assertFalse(info["complete"])
        self.assertEqual(info["stopped"], "nullity")
        info, result = compatible(choices[:10], 1, 1, budget=3)
        self.assertFalse(info["complete"])
        self.assertEqual(info["stopped"], "budget")


if __name__ == "__main__":
    unittest.main()
