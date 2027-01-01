"""Small deterministic checks, independent of the corpus and transformer weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wassermark.meaning_protocol import Conflict, Found

from . import evaluate, report, levels, punctuation
from .protocol import Packet, change, digest, packets, words
from .review import assemble, replacements, sample


def sent(text, index=0, writer="new"):
    return Packet(index, str(index+1), writer, "ok", "P", text)


class StressTest(unittest.TestCase):
    def test_auto(self):
        for result, outcome in [
            (Found("a", "P", True), ("ok", "P")),
            (Found("b", "G"), ("wrong", "G")),
            (Found("a", "C"), ("weak_ok", "C")),
            (Found("b", "D-short"), ("weak_wrong", "D-short")),
            (Conflict(("a", "b")), ("ambiguous", "")),
            (None, ("none", "")),
        ]:
            self.assertEqual(evaluate.verdict(result, "a"), outcome)

    def test_classes(self):
        a = "Ёлки росли. На холме."
        for b, kind, groups, edits in [
            (a, "copy", "equal", 0),
            ("Елки росли.   НА ХОЛМЕ!", "surface", "equal", 0),
            ("Елки росли на холме!", "surface", "resized", 0),
            ("Дубы росли. На холме.", "words", "one", 1),
            ("Дубы росли. Высоко на холме.", "words", "many", 2),
        ]:
            self.assertEqual(change(a, b), kind)
            self.assertEqual(evaluate.group_class(a, b), groups)
            self.assertEqual(evaluate.distance(words(a), words(b)), edits)

    def test_offsets(self):
        r = sent("  Стало тихо.\n\n  Птицы замолчали. \r\n")
        lookup = {digest(s): {"rut5": s.upper()} for _, (_,s) in r.spans("full")}
        full = list(replacements(r, "full", "rut5", lookup))
        self.assertEqual(assemble(r.text, full), r.text.upper())
        local = list(replacements(r, "local", "rut5", lookup))
        self.assertEqual(len(local), 1)
        self.assertEqual(assemble(r.text, local), r.text.replace(local[0].before, local[0].after))

    def test_boundaries(self):
        text = "Круг. В 325 г. до н.э. и н. э."
        after = punctuation.substitute(text)
        self.assertEqual(after.count("."), 1)
        self.assertEqual(words(text), words(after))

    def test_levels(self):
        row = sent(" ".join(f"Сегодня день номер {i}." for i in range(12)))
        lookup = {digest(s): {"rut5": s.upper()} for _, (_,s) in row.spans("full")}
        spans = list(replacements(row, "full", "rut5", lookup))
        nested = dict(levels.groups(row, spans))
        self.assertEqual(nested["1"], list(replacements(row, "local", "rut5", lookup)))
        self.assertEqual(nested["all"], spans)
        prev = []
        for name, selected in nested.items():
            self.assertTrue(set(prev) <= set(selected))
            self.assertEqual(len(selected), 12 if name == "all" else int(name))
            self.assertEqual(selected, sorted(selected, key=lambda s: s.start))
            prev = selected

    def test_refused(self):
        r = sent("Стало тихо.")
        missing = Packet(0, "1", "old", "refused", "", "")
        outputs = {digest(r.text): {"rut5": r.text, "opus": "Стало темно."}}
        decoders = {
            "new": lambda s: Found(r.payload(), "P") if s == r.text else Found("wrong", "P"),
            "old": lambda s: None,
        }
        with patch.object(evaluate, "READERS", decoders):
            _, trials = evaluate.evaluate([r, missing], outputs, ("local",))
        x = [t for t in trials if t["channel"] == "rut5"]
        y = [t for t in trials if t["channel"] == "opus"]
        self.assertEqual(report.paired(x)["all"]["new_only"], 1)
        self.assertEqual(report.paired(y)["all"]["neither"], 1)
        self.assertEqual(report.method(x, [], "old")["all"]["n"], 1)
        self.assertEqual(report.method(x, [], "new")["changed_words"]["n"], 0)
        self.assertEqual(report.method(y, [], "new")["readers"]["new"], {"wrong": 1})
        self.assertEqual(report.method(y, [], "old")["ready"]["n"], 0)

    def test_review(self):
        rows = [sent(f"Начался {i} день.", i) for i in range(12)]
        values = {digest(r.text): {"rut5": r.text if not r.index else r.text+"Снова!",
                                   "opus": r.text.upper()} for r in rows}
        cases = list(sample(rows, values, "local"))
        self.assertEqual([r[3] for r in cases], list(range(1,11)))

    def test_blind_report(self):
        rows = [sent("Стало тихо.", i, writer) for i in range(80)
                for writer in ("new", "old")]
        outputs = {digest("Стало тихо."): {"rut5": "Стало тихо!", "opus": "Стало темно."}}
        # Same payload in all toy rows isolates the effect of abstention.
        def decode(text):
            return Found("a", "P") if text != "Стало темно." else None
        decoders = {"new": decode, "old": decode}
        scopes = ("local","full")
        with patch.object(evaluate, "READERS", decoders), patch.object(Packet, "payload", return_value="a"):
            clean, trials = evaluate.evaluate(rows, outputs, scopes)
        data = report.summarize(clean, trials, [], scopes)
        self.assertEqual(data["full_opus"]["new"]["changed_words"]["n"], 20)
        self.assertEqual(data["full_rut5"]["new"]["change"]["surface"]["ok"], 20)
        self.assertEqual(data["local_opus"]["paired"]["changed_words"]["neither"], 80)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name, items in [("clean", clean), ("trials", trials), ("sample", [])]:
                evaluate.write_csv(folder/f"{name}.csv", items)
            (folder/"summary.json").write_text(json.dumps(data))
            self.assertEqual(report.from_csv(folder), data)

    def test_read_bound(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for i in range(80):
                row = dict(index=i, id=str(i+1), n=1000, trials={
                    w+"-raw0": {"clean":"refused"} for w in ("new", "old")})
                (folder/f"{i:03d}-1000.metrics").write_text(json.dumps(row))
            self.assertEqual(len(list(packets(folder))), 160)


if __name__ == "__main__":
    unittest.main()
