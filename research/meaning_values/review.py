"""Render a shuffled private deck and summarize notes without publishing prose."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from wassermark.meaning_values import equivalent

SEED = 165471
CODES = {"number", "unit", "meaning", "grammar", "style", "unclear"}

# Pairs for corrupting an amount or a unit independently of the generator.
SUBSTITUTIONS = {
    "number": [
        "два три четыре пять шесть семь восемь девять десять",
        "две три четыре",
        "двух трёх четырёх пяти шести семи восьми девяти десяти",
        "полтора два",
        "один два",
        "пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
        "двадцать тридцать сорок пятьдесят шестьдесят",
        "двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти",
        "двести триста четыреста пятьсот",
        "седьмое восьмое девятое",
        "вдвое втрое вчетверо",
        "тысячи миллиона миллиарда",
        "тысяч миллионов миллиардов",
        "млн млрд трлн",
    ],
    "unit": [
        "долларов рублей евро",
        "секунд минут часов дней недель месяцев лет сезонов десятилетий",
        "секунды минуты недели",
        "часа дня месяца года",
        "час день месяц год",
        "сутки неделю",
        "м км см мм",
        "метр километр сантиметр миллиметр",
        "метрах километрах сантиметрах миллиметрах",
        "метров километров сантиметров миллиметров",
    ],
}


def corruptions(phrase):
    for m in re.finditer(r"[0-9]|[а-яё]+", phrase, flags=re.I):
        prefix, word, suffix = phrase[: m.start()], m[0].lower(), phrase[m.end() :]
        if word.isdigit():
            for digit in "0123456789":
                if digit != word:
                    yield "digit", prefix + digit + suffix
            continue
        for label, groups in SUBSTITUTIONS.items():
            others = set()
            for group in groups:
                options = group.split()
                if word in options:
                    others.update(options)
            for other in sorted(others - {word}):
                yield label, prefix + other + suffix


def integrity(data):
    result = {"source": Counter(), "edited": Counter()}
    covered = 0
    for i, (_, _, row) in enumerate(data, 1):
        if "trial" in row:
            continue
        left, right = row["window"].split(" → ")
        old, new = left.rsplit("[", 1)[1], right.split("]", 1)[0]
        kind = row["kind"]
        if not equivalent(old, new, kind):
            raise ValueError(f"unrecognized proposal on card {i}")
        checked = False
        for side, raw in (("source", old), ("edited", new)):
            for label, changed in corruptions(raw):
                pair = (changed, new) if side == "source" else (old, changed)
                if equivalent(*pair, kind):
                    raise ValueError(f"accepted {side} {label} corruption on card {i}")
                result[side][label] += 1
                checked = True
        covered += checked
    return {"covered": covered, "rejected": result}


def cards(rows):
    rng = random.Random(SEED)
    rng.shuffle(rows)
    for i, row in enumerate(rows, 1):
        window = row["window"].replace("\n", " ").replace("\r", " ")
        a, marker, b = window.partition(" → ")
        left, open_, old = a.rpartition("[")
        new, close, right = b.partition("]")
        if not (marker and open_ and close):
            raise ValueError(f"unreadable window {i}")
        flip = rng.getrandbits(1)
        pair = (new, old) if flip else (old, new)
        line = f"{i:03d} {left}⟦{pair[0]} | {pair[1]}⟧{right}\n"
        yield line, ("A" if flip else "B"), row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--deck", type=Path, help="Local only. Never commit.")
    parser.add_argument(
        "--notes", type=Path, help="JSON with flags mapping card numbers to side and code."
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.audit.read_text().splitlines()]
    data = list(cards(rows))
    content = "".join(card[0] for card in data)
    digest = hashlib.sha256(content.encode()).hexdigest()
    if args.deck:
        with args.deck.open("x", encoding="utf-8") as deck:
            deck.write(content)
    if not args.notes:
        print(digest, len(data))
        return
    notes = json.loads(args.notes.read_text())
    if notes["deck_sha256"] != digest or notes["size"] != len(data):
        raise ValueError("notes belong to a different deck")
    flags = notes["flags"]
    if not set(flags) <= {str(k) for k in range(1, len(data) + 1)}:
        raise ValueError("unknown card")
    verdicts = {k: Counter() for k in ("offered", "raw0", "raw1", "raw2")}
    for i, (_, changed, row) in enumerate(data, 1):
        group = f"raw{row['trial']}" if "trial" in row else "offered"
        verdict = "both_ok"
        if str(i) in flags:
            side, code = flags[str(i)]
            if side not in {"A", "B", "both"} or code not in CODES:
                raise ValueError(f"unknown verdict for card {i}")
            verdict = code if side in {"both", changed} else "source_" + code
        verdicts[group][verdict] += 1
    print(json.dumps({"seed": SEED, "summary": verdicts, "integrity": integrity(data)}, indent=2))


if __name__ == "__main__":
    main()
