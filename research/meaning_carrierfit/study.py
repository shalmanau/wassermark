"""One-sided versus two-sided form coverage, trained without test articles."""

from __future__ import annotations

import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from wassermark.meaning_boundary import columns
from wassermark.meaning_graph import Graph
from wassermark.meaning_native import prepare
from wassermark.meaning_select import capacity
from wassermark.meaning_skeleton import TYPES, Skeleton, classify
from wassermark.meaning_substitute import _load, _norm
from wassermark.meaning_text import WORD_RE, Edit, _digest, _pieces


def lexicons(folder):
    bank = _load(folder)
    g = Graph(folder / "graph.json")

    @lru_cache(None)
    def forms(s):
        if not re.fullmatch("[а-яё]+", s):
            return {s}
        p = g.parse(s)[0]
        if not p.is_known or p.tag.POS not in (
            "VERB",
            "INFN",
            "ADJF",
            "ADJS",
            "NOUN",
            "GRND",
            "PRTF",
            "PRTS",
        ):
            return {s}
        return {s} | {
            _norm(i.word)
            for i in p.lexeme
            if i.tag.POS not in ("PRTF", "GRND", "PRTS") and bank.uni(_norm(i.word)) >= 1
        }

    out = {k: set() for k in ("sides", "one", "paired", "rich")}
    for (u, v), (ok, n) in sorted(bank.evidence.items()):
        ok2, n2 = bank.evidence.get((v, u), (0, 0))
        if not ok + ok2:
            continue
        items = set(u.split()) ^ set(v.split())
        if not items:
            continue
        for word in items:
            out["rich"].update(forms(word))
        if ok + ok2 < 3 or 2 * (ok + ok2) < n + n2:
            continue
        out["sides"].update(items)
        series = sorted((sum(bank.uni(w) for w in forms(word)), word) for word in items)
        out["one"].update(forms(series[0][1]))
        for word in items:
            out["paired"].update(forms(word))
    return out


class Trial(Skeleton):
    def __init__(self, p, lex, shape):
        super().__init__(p)
        self.lex = lex
        self.shape = shape

    def symbol(self, word):
        if self.shape == "old":
            return classify(word)
        if not word or word in self.lex:
            return word
        if word.isnumeric():
            return "#"
        if len(word) < 4:
            return "short" if self.shape == "length" else word
        if self.shape == "ending":
            if word.endswith(
                (
                    "ое",
                    "ая",
                    "ую",
                    "ых",
                    "ый",
                    "ий",
                    "ом",
                    "ого",
                    "ему",
                    "ому",
                    "ыми",
                    "ые",
                    "ее",
                    "ой",
                    "ые",
                    "их",
                    "ей",
                )
            ):
                return "qual"
            if word.endswith(
                (
                    "ть",
                    "ся",
                    "сь",
                    "ется",
                    "ать",
                    "ить",
                    "ут",
                    "ют",
                    "ла",
                    "ли",
                    "ло",
                    "али",
                    "ал",
                    "ил",
                    "ит",
                    "ет",
                )
            ):
                return "act"
        return "*"

    def _links(self, left, seq, right):
        prev = self.symbol(left).encode()
        out = 0
        for word in (*seq, right):
            label = self.symbol(word).encode()
            out ^= _digest(self.key, b"edge:" + prev + b"\0" + label)
            prev = label
        return out


def perturb(d):
    rng = random.Random(158004 + int(d["id"]))
    pool = [
        m[0].lower().replace("ё", "е")
        for m in WORD_RE.finditer(d["text"])
        if len(m[0]) > 3 and m[0].isalpha()
    ]
    for w in rng.sample(pool, 12):
        yield w, rng.choice([z for z in pool if z != w])


def collect(root):
    for src, directory in [("dev", "v6"), ("wiki-extra", "wiki-b"), ("gazeta", "news-b")]:
        for d in map(json.loads, (root / (src + ".jsonl")).open()):
            t, x = d["text"], d["id"]
            groups = json.loads((root / directory / (x + ".bank")).read_bytes())
            bank = prepare(t, [Edit(**e) for v in groups.values() for e in v])
            yield d, bank


def run(root, out):
    sets = lexicons(root / "runtime")
    users = list(collect(root))
    results = {}
    for name in ["base", "sides", "paired", "one", "rich"]:
        for shape in (
            ["old", "short", "ending"] if name == "base" else ["length", "short", "ending"]
        ):
            lex = set(TYPES) | sets.get(name, set())
            values = {}
            for d, bank in users:
                s = Trial(_pieces(d["text"]), lex, shape)
                choices, _ = columns(s, bank, 44)
                cap = capacity(choices)
                ok = sum(s.symbol(x) == s.symbol(y) for x, y in perturb(d))
                values[d["id"]] = [round(cap, 3), ok]
            previous = results.get("base-old", values)
            diffs = [v[0] - previous[x][0] for x, v in values.items()]
            print(
                name,
                shape,
                len(lex),
                round(median(x[0] for x in values.values()), 2),
                round(median(diffs), 2),
                round(mean(diffs), 2),
                round(mean(x[1] for x in values.values()) / 12, 3),
                flush=True,
            )
            results[name + "-" + shape] = values
            (out / (name + ".lex")).write_text(json.dumps(sorted(lex), ensure_ascii=False))
    (out / "results.json").write_text(json.dumps(results))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
