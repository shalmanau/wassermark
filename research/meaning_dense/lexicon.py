"""Screen extra S70 candidates outside the S154 development bank."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from research.inline_s70.resources import Lexicon, checked, normalize, parses
from research.meaning_dense.audit import documents
from wassermark import meaning_native, meaning_substitute, meaning_syntax
from wassermark.meaning_constructions import _frozen
from wassermark.meaning_editor import sentences


def residual(root, parser):
    for group, i, text, old in documents(root):
        occupied = meaning_native._protected_blocks(text)
        for e in meaning_native.prepare(text, old, compose=False):
            occupied[e.start : e.end] = b"\1" * (e.end - e.start)
        for off, s in sentences(text):
            spans = tuple(meaning_syntax._TOKEN.finditer(s))
            tokens = tuple(m[0] for m in spans)
            lock = _frozen(tokens)
            if lock is None or not 3 <= len(tokens) <= 130:
                continue
            tree = parser.parse(tokens)
            if not tree:
                continue
            for j, (u, m) in enumerate(zip(tree, spans, strict=True)):
                if (
                    u.pos not in {"NOUN", "ADV", "VERB", "ADJ"}
                    or not u.word.isalpha()
                    or not u.word.islower()
                ):
                    continue
                start = off + m.start()
                if j in lock or any(occupied[start : off + m.end()]):
                    continue
                if (
                    normalize(u.lemma) in {"быть", "являться", "мочь", "стать", "один", "первый"}
                    or len(u.word) < 4
                ):
                    continue
                left = normalize(tree[j - 1].word) if j else "."
                right = normalize(tree[j + 1].word) if j + 1 < len(tree) else "."
                yield (group, i, start), u, left, right


def support(bank, left, right, source, dest):
    drop = 0.4 * math.log((bank.uni(dest) + 1) / (bank.uni(source) + 1))
    first = math.log((bank.bi(left, dest) + 0.25) / (bank.bi(left, source) + 0.25))
    last = math.log((bank.bi(dest, right) + 0.25) / (bank.bi(source, right) + 0.25))
    return min(0, first - drop) + min(0, last - drop)


def run(root, resources):
    from navec import Navec

    lex = Lexicon(resources)
    vectors = Navec.load(
        checked(resources, "lib/natasha/data/emb/navec_news_v1_1B_250K_300d_100q.tar")
    )
    models = root / "runtime"
    parser = meaning_syntax._load("ru", (models / "parser").resolve())
    bank = meaning_substitute._load(models)
    total = Counter()
    chosen = Counter()
    positions = set()
    for site, u, left, right in residual(root, parser):
        x = normalize(u.lemma)
        for form, (risk, ambiguity, count, f1, f2) in lex.proposals(u.word, u.lemma, u.pos):
            if risk > 20 or f2 < 250 or f1 - f2 > 160:
                continue
            y = normalize(parses(form)[0].normal_form)
            if x == y or min(len(y), len(x)) < 3 or x.startswith("не") != y.startswith("не"):
                continue
            corr = round(float(vectors.sim(x, y)), 3) if x in vectors and y in vectors else 0
            if corr < 0.35 and count == 1 and ambiguity > 0:
                continue
            total[(x, y)] += 1
            if count != 2 or ambiguity > 1 or corr < 0.5:
                continue
            if support(bank, left, right, normalize(u.word), normalize(form)) < -1.6:
                continue
            chosen[(x, y)] += 1
            positions.add(site)
    print("Distinct pairs, instances", len(total), total.total())
    print("Filtered pairs, instances, sites", len(chosen), chosen.total(), len(positions))
    for (x, y), n in chosen.most_common():
        print(x, y, n, sep="\t")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("resources", type=Path)
    args = cli.parse_args()
    run(args.root, args.resources)
