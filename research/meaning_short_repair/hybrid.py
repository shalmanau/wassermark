"""Exploratory one-branch alternatives outside the economical long4 intervals."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from .sources import KEYS, sources
from .verify import attacks
from wassermark import meaning_short_compat as compat
from wassermark import meaning_short_repair as short
from wassermark import meaning_text as old
from wassermark.meaning_select import capacity, select

DENOM = 1 << 14
LOWER = 59*64
PRIORITY = LOWER + 26**2 + 33**2
MODES = ("shared", "q3", "q4", "q5", "rank")


@dataclass(frozen=True)
class Rule:
    kind: str
    spec: short.Schedule
    mass: int
    suffix: int

    def eligible(self, message):
        return (message in compat._LOWER or
                (self.mass == PRIORITY and len(message) == 2 and short._eligible(message)))

    def measure(self):
        weight = Fraction(self.mass, DENOM)
        if self.kind != "shared":
            weight = 2*weight + (1-weight)/(1 << self.suffix)
        return weight*self.spec.volume/(1 << self.spec.check)


def choose(n, mode):
    limits = compat.budget(n)
    if limits and limits.check == old.CHECK+n.bit_length():
        return Rule("sparse", short.schedule(n, "long4"), LOWER, limits.suffix)
    first = short.schedule(n, "q6")
    h0 = first.check-old.CHECK
    units = 1 << h0
    rest = units-first.volume
    if not rest:
        return None
    if mode == "shared":
        for mass in (PRIORITY, LOWER):
            if mass*first.volume <= rest*DENOM:
                return Rule("shared", first, mass, 0)
        return None
    ranks, scale = short._ranks(n)
    choices = []
    for h in range(1, h0+2):
        allocation = ((rest << h)*DENOM*32) // (units*(63*PRIORITY+DENOM))
        if allocation < 3*n+1:
            continue
        if mode == "rank":
            k = min(6, (1+(allocation-1)//n).bit_length()-1)
            extra = 0 if k == 6 else (allocation-1-n*((1 << k)-1)) >> k
        else:
            k, extra = int(mode[-1]), 0
        spec = short.Schedule(n, k, extra, old.CHECK+h, True)
        if spec.volume > allocation or spec.labels >= spec.check:
            continue
        available = (rest << h)*DENOM - units*spec.volume*2*PRIORITY
        needed = units*spec.volume*(DENOM-PRIORITY)
        tail = ((needed-1)//available).bit_length()
        assert 0 <= tail <= 5
        score = (n-extra)*ranks[k]+extra*ranks[spec.maximum] - h*scale
        choices.append((score, -h, Rule("matrix", spec, PRIORITY, tail)))
    return max(choices)[2] if choices else None


class Alternative(short._Profile):
    def __init__(self, p, key, rule):
        super().__init__(p, key, "q6")
        self.rule = rule
        self.spec = rule.spec
        self.check = self.spec.check
        self.label_bits = self.spec.labels

    def read(self):
        value, corrected = self._repair(self.value())
        if value is None or value & ((1 << (self.check-1))-1):
            return None
        high = value & (1 << (self.check-1))
        frame = value >> self.check
        text = old.deserialize(frame, old.WIDTH-self.check)
        if not text or not old.valid_message(text):
            return None
        eligible = self.rule.eligible(text)
        if self.rule.kind == "shared" and not high:
            return None
        if high and not eligible:
            return None
        width = old.serialize(text)[1]
        suffix = 0 if eligible else self.rule.suffix
        free = int(eligible and self.rule.kind != "shared")
        if (self.check+width+suffix > old.WIDTH or self.check+width+suffix-free > self.spec.bits
                or (frame >> width) & ((1 << suffix)-1)):
            return None
        return old.Decoded(text, True, corrected)

    def problem(self, edits, message):
        eligible = self.rule.eligible(message)
        shared = self.rule.kind == "shared"
        if shared and not eligible:
            return None
        frame, size = old.serialize(message)
        free = eligible and not shared
        width = self.check + size + (0 if eligible else self.rule.suffix)
        if width-free > self.spec.bits or width > old.WIDTH:
            return None
        choices, variants = old._options(self.p, self, edits, width)
        if capacity(choices)+5 < width-free:
            return None
        target = ((frame << self.check) ^ self.value()) & ((1 << width)-1)
        if shared:
            target ^= 1 << (self.check-1)
        elif free:
            bit = self.check-1
            choices = [replace(c, delta=short._drop(c.delta, bit)) for c in choices]
            target = short._drop(target, bit)
            width -= 1
        return choices, variants, target, width


def decode(text, key, mode):
    p = old._pieces(text)
    if not p.n:
        return compat.Reading("empty")
    first = old._Profile(p, True, key).read()
    if first:
        return compat.Reading("ok", (first,))
    rule = choose(p.n, mode)
    if rule and rule.kind == "sparse":
        return compat.decode(text, key=key)
    extra = Alternative(p, key, rule).read() if rule else None
    return compat._resolve(None, extra, old._Profile(p, False, key).read())


def candidate_sets(options, target, width):
    first = select(options, target, width)
    if first is None:
        return
    yield first
    seen = {first}
    for i in first[:4]:
        next_choice = select(options[:i]+options[i+1:], target, width)
        if next_choice is not None:
            current = tuple(k + (k >= i) for k in next_choice)
            if current not in seen:
                yield current
                seen.add(current)


def trial(doc, key, msg, mode, rule):
    if rule.kind == "sparse":
        return compat.encode_extra(doc.text, msg, doc.edits, key=key)
    profile = Alternative(old._pieces(doc.text), key, rule)
    problem = profile.problem(doc.edits, msg)
    if problem is None:
        return None
    options, variants, target, width = problem
    errors = None
    for indices in candidate_sets(options, target, width):
        edits = tuple(sorted((variants[i] for i in indices), key=lambda x: x.start))
        marked = old.apply(doc.text, edits)
        result = decode(marked, key, mode)
        if result != compat.Reading("ok", (old.Decoded(msg, True),)):
            continue
        if rule.kind == "matrix":
            previous = old._Profile(old._pieces(marked), True, key)
            if errors is None:
                errors = compat._errors(previous)
            if not compat._certified(previous, errors, msg):
                continue
        return old.Encoded(marked, edits, True, width)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", nargs="+", default=("fast", "bank3", "s89", "s90", "s96s99", "joint", "s108"))
    args = parser.parse_args()
    base = {}
    for family in args.families:
        with (args.runs/(family+".csv")).open() as stream:
            for r in csv.DictReader(stream):
                if r["scheme"] == "q6":
                    base[family,r["doc"],int(r["key"])] = r
    rows = []
    for doc in sources(args.root, args.families):
        n = old._pieces(doc.text).n
        record = dict(family=doc.family, doc=doc.label, n=n, old={}, rules={}, added=[])
        results = {}
        for mode in MODES:
            rule = choose(n, mode)
            if not rule:
                continue
            assert rule.measure()+Fraction(1+old.MASK*n, 1 << old.check_width(n, True)) <= Fraction(1, 2048)
            record["rules"][mode] = [rule.kind, rule.spec.base, rule.spec.extras, rule.spec.check, rule.suffix]
            for i, key in enumerate(KEYS):
                for msg in ("h", "hu"):
                    if int(base[doc.family,doc.label,i][msg+"_success"]):
                        continue
                    idx = (rule, i, msg)
                    if idx not in results:
                        packet = trial(doc, key, msg, mode, rule)
                        if packet:
                            results[idx] = dict(success=True, width=packet.width,
                                                edits=[doc.edits.index(e) for e in packet.edits],
                                                cost=round(sum(e.cost for e in packet.edits), 4),
                                                digest=sha256(packet.text.encode()).hexdigest())
                        else:
                            results[idx] = None
                    if results[idx]:
                        record["added"].append(dict(mode=mode, key=i, message=msg, **results[idx]))
        for msg in ("h", "hu"):
            record["old"][msg] = sum(int(base[doc.family,doc.label,i][msg+"_success"]) for i in range(3))
        rows.append(record)
        print(doc.family, doc.label, record["old"], Counter((x["mode"],x["message"]) for x in record["added"]),
              flush=True)
    args.output.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
