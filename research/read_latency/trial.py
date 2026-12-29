"""Replay the exact R10c public dispatch with eager versus lazy city dictionaries."""
from __future__ import annotations
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from wassermark import daylight_reader as dr, cities, entities, event_extra, event_text
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey, gs

HERE = Path(__file__).parent
PAYLOAD = "парк".encode()
VALUE = int.from_bytes(PAYLOAD, "big")


def previous(text, *, reserve=False):
    """Eager version at 118567e, with the same validated theme words."""
    import math
    if not isinstance(text, str):
        raise TypeError("Provide plain text")
    vocabulary = dr.words(text)
    count = len(dr.cues() & vocabulary)
    if count < 2:
        return None
    lookup = cities.vocabulary()[1]
    places = frozenset(lookup[s] for s in vocabulary if s in lookup)
    req = cities.public(places)
    if req is not None and math.nextafter(req[2], math.inf) <= dr.LIMIT:
        return places, req[2]
    if reserve and count >= 8 and places:
        return places, 0.
    return None


class Eager(CompleteExerciseReader):
    @staticmethod
    def select(text):
        return previous(text, reserve=True)


def clear():
    for table in (dr.cues, cities.vocabulary, event_extra._load, event_text.vocabulary,
                  event_text.aliases, entities.vocabulary, entities._lookup,
                  gs.gv._lookup, gs.gv.ge._load):
        table.cache_clear()


def readers():
    k = ExerciseKey.demo(2039)
    return dict(eager=Eager(None, k), lazy=CompleteExerciseReader(None, k))


def examples(r):
    events = r.events.encode(PAYLOAD)
    for lang in ("ru", "en"):
        raw = r.events.write(PAYLOAD, lang=lang)
        first = event_extra.terms(events, lang)[0][0]
        assert raw.count(first) == 1
        yield lang, raw
        yield lang + "_missing", raw.replace(first, "Другой" if lang == "ru" else "Other")


def verify():
    from itertools import combinations
    r = readers()["lazy"]
    texts = []
    for path in ("word_boundary/answers.json", "proofreading/edited.json"):
        texts.extend(x["text"] for x in json.loads((HERE.parent / path).read_bytes()))
    for name in ("edited_orders", "event_overflow"):
        texts.extend(json.loads(row)["text"] for row in
                     (HERE.parent / name / "outputs.jsonl").read_text().splitlines())
    assert len(texts) == 706
    texts.extend(t for _, t in examples(r))
    forms = [r.cities.write(bits, 15 if bits else None, lang=lang)
             for lang in cities.LANGS for bits in (0, 8, 16)]
    texts.extend(forms)
    words = sorted(dr.words(dr._CUES))
    base = cities.render((0, 1, 48, 49), "ru")
    names = " ".join(w for w in dr.words(base) if w in cities.vocabulary()[1])
    assert len(cities.extract(names)) == 4
    texts.extend([names, "", "sun " + names, "Солнце " * 7 + names])
    for s in words:
        texts.append(f"{s} {s.upper()} {names}")
    for a, b in combinations(words, 2):
        texts.append(f"{a.upper()} {b} {names}")
    for reserve in (False, True):
        for text in texts:
            assert previous(text, reserve=reserve) == dr._request(text, reserve=reserve)
        assert all(dr._request(text, reserve=reserve) for text in forms)
    return dict(documents=706, cases=len(texts), settings=2, mismatches=0)


def timed(r, text):
    start = time.process_time_ns()
    hit = r.detect(text)
    elapsed = (time.process_time_ns() - start) / 1e6
    assert (hit.detected, hit.bits, hit.value, hit.channels) == (True, 64, VALUE, ("events",))
    return elapsed, hit


def summary(values):
    import numpy as np
    return {k: [round(float(v), 4) for v in np.percentile(row, (50, 95))]
            for k, row in values.items()}


def fresh_process(text, rng):
    # One process per observation, including import, key construction and read.
    res = {k: [] for k in ("eager", "lazy")}
    inner = {k: [] for k in res}
    for _ in range(5):
        for k in rng.sample(list(res), k=2):
            start = time.monotonic_ns()
            t = float(subprocess.check_output([sys.executable, "-m", "research.read_latency.trial",
                                               "--child", k], input=text.encode()))
            res[k].append((time.monotonic_ns() - start) / 1e6)
            inner[k].append(t)
    return dict(n=5, startup_wall=summary(res), detect_cpu=summary(inner))


def run():
    report = {"verification": verify(), "units": "ms, p50 then p95", "series": {}}
    rng = random.Random(638011)
    both = readers()
    ok = True
    for name, text in examples(both["lazy"]):
        block = {}
        for label, n in (("cleared", 21), ("warm", 200)):
            samples = {k: [] for k in both}
            if label == "warm":
                for r in both.values():
                    timed(r, text)
            for _ in range(n):
                pair = []
                for key in rng.sample(list(both), k=2):
                    if label == "cleared":
                        clear()
                    dt, hit = timed(both[key], text)
                    samples[key].append(dt)
                    pair.append(hit)
                assert pair[0] == pair[1]
            block[label] = summary(samples)
        block["saved_percent"] = round(100*(1-block["cleared"]["lazy"][0]/block["cleared"]["eager"][0]), 3)
        ok &= block["saved_percent"] >= 20 and block["warm"]["lazy"][0] <= block["warm"]["eager"][0]+.3
        report["series"][name] = block
        print(name, block, flush=True)
    report["process"] = fresh_process(dict(examples(both["lazy"]))["ru_missing"], rng)
    report["passed"] = ok
    print(report["process"], "pass", ok)
    (HERE/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        cls = {"eager": Eager, "lazy": CompleteExerciseReader}[sys.argv[2]]
        print(timed(cls(None, ExerciseKey.demo(2039)), sys.stdin.read())[0])
    else:
        run()
