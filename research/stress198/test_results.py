"""Integrity checks on the redacted research tables, without any model calls."""

from collections import defaultdict
import csv
from pathlib import Path
import unittest

from .levels import LEVELS
from .protocol import CHANNELS, LIMITS, WRITERS
from .report import from_csv

HERE = Path(__file__).parent


def read(name, sep=","):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def key(r):
    return int(r["index"]), r["writer"], r["channel"]


class Measurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = {(int(r["index"]), r["writer"]): r for r in read("clean.csv")}
        cls.data = {(*key(r), r["scope"]): r for r in read("trials.csv")}

    def test_outcomes(self):
        from_csv(HERE)
        self.assertEqual(len(self.data), 400)
        for (i,w,channel,scope), row in self.data.items():
            source = self.clean[i,w]
            self.assertEqual(source["clean"], row["clean"])
            if row["clean"] != "ok":
                self.assertEqual(row[w], "")
                continue
            self.assertRegex(row["output_sha"], "^[0-9a-f]{64}$")
            self.assertEqual(row["change"] == "copy", row["output_sha"] == source["sha"])
            if row["change"] == "copy":
                self.assertEqual(row[w], "ok")
            if row["mode"] == "P" and row["groups"] == "one":
                self.assertEqual(row[w], "ok")
            if scope == "full":
                self.assertEqual(row["input_sha"], source["sha"])

    def test_review(self):
        labels = {r["key"]: r for r in read("review.tsv", "\t")}
        sample = read("sample.csv")
        self.assertEqual(set(labels), {r["key"] for r in sample})
        for row in sample:
            label = labels[row["key"]]
            for k in ("meaning", "language_issue"):
                self.assertEqual(label[k], row[k])
            self.assertEqual(self.data[*key(row),row["scope"]]["change"], "words")
        for writer in WRITERS:
            for channel in CHANNELS:
                subset = [r for r in sample if r["writer"] == writer and r["channel"] == channel]
                for scope in LIMITS:
                    chosen = [int(r["index"]) for r in subset if r["scope"] == scope]
                    eligible = [i for i in range(LIMITS[scope])
                                if self.data[i,writer,channel,scope]["change"] == "words"]
                    expected = eligible[:10] if scope == "local" else [i for i in eligible[:2] for _ in range(3)]
                    self.assertEqual(chosen, expected)

    def test_levels(self):
        nested = defaultdict(dict)
        for row in read("levels.csv"):
            nested[key(row)][row["level"]] = row
        self.assertEqual(len(nested), 4*LIMITS["full"])
        for article, rows in nested.items():
            self.assertEqual(tuple(rows), LEVELS)
            if self.clean[article[:2]]["clean"] != "ok":
                self.assertEqual({r["status"] for r in rows.values()}, {"unsent"})
                continue
            for level, scope in [("1","local"),("all","full")]:
                main = self.data[*article,scope]
                self.assertEqual(rows[level]["sha"], main["output_sha"])
                self.assertEqual(rows[level]["status"], main[article[1]])
            changed = [int(r["words"]) for r in rows.values()]
            self.assertEqual(changed, sorted(changed))

    def test_abbreviations(self):
        for row in read("punctuation.csv"):
            main = self.data[*key(row),"local"]
            self.assertEqual(row["model_sha"], main["output_sha"])
            self.assertEqual(row["baseline"], main[row["writer"]])
            self.assertNotEqual(row["model_sha"], row["control_sha"])


if __name__ == "__main__":
    unittest.main()
