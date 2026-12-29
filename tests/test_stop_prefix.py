"""Synthetic checks of stopping, lookahead and condition masking."""
from types import SimpleNamespace
import unittest

from research.stop_prefix.blind import packets
from research.stop_prefix.prefix import boundaries, stop_case


class TokenPieces:
    @staticmethod
    def decode(ids):
        return "".join(ids)


def decision(worst):
    return SimpleNamespace(clean=min(.009,worst),worst=worst)


class TestStop(unittest.TestCase):
    def test_endings(self):
        text = '1. Mr. Brown pays e.g. 3.14 dollars.\n2. "Do you agree?" Now'
        self.assertEqual([text[:k][-3:] for k in boundaries(text)],["rs.",'e?"'])

    def test_lookahead_and_minimum(self):
        chunks = ["This. "]*5 + ["Six."," Seven", ".", " More"]
        seen = []
        def check(text):
            seen.append(text)
            return decision(.01)
        r = stop_case("".join(chunks),False,chunks,TokenPieces,check)
        self.assertTrue(seen[0].endswith("Six."))
        self.assertEqual((r["displayed_after"],r["paid"],r["saved"]),(6,7,2))
        self.assertEqual(len(r["attempts"]),1)

    def test_joint_token(self):
        chunks = ["First. "]*5 + ["Six. Se","ven.", " More"]
        r = stop_case("".join(chunks),False,chunks,TokenPieces,lambda s:decision(.001))
        self.assertEqual((r["displayed_after"],r["paid"],r["saved"]),(6,6,2))

    def test_fallback(self):
        chunks = ["First. "]*5 + ["Six."," More"]
        r = stop_case("".join(chunks),True,chunks,TokenPieces,lambda s:decision(.2))
        self.assertEqual((r["changed"],r["saved"],r["found"]),(False,0,False))
        self.assertEqual(r["displayed_after"],6)

    def test_fewer_sentences(self):
        chunks = ["First. "]*4 + ["Last."]
        r = stop_case("".join(chunks),False,chunks,TokenPieces,lambda s:decision(.001))
        self.assertEqual((r["attempts"],r["saved"],r["ceiling"]),([],0,0))

    def test_masking(self):
        self.assertEqual(sum(len(items) for _,_,items in packets()),40)
        self.assertEqual(sum(len(uses) for _,_,items in packets() for _,uses in items),48)


if __name__ == "__main__":
    unittest.main()
