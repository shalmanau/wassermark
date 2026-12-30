"""Reproduce S108. Only metrics and source hashes belong in the repository."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from random import Random
from time import process_time

from wassermark import meaning_subject as subject
from wassermark.meaning_editor import sentences
from wassermark.meaning_short import tentative, write_short
from wassermark.meaning_text import (
    SEED, Edit, _Profile, _pieces, apply, decode, encode, estimate, words,
)

DEV = "e013f3be4f43672fe7396d8f5cc9946220e98e20acee2c332cb55a09254324c1"
KEYS = (SEED, SEED+b"/test-1", SEED+b"/test-2")
PROFILE = {"wiki-4462917", "wiki-4462964", "wiki-4463057", "wiki-4463078"}
NEWS = ("ru-98", "ru-438", "ru-788", "ru-921", "ru-1633", "ru-2216")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def digest(s):
    return sha256(s.encode()).hexdigest()


def sources(dev, bank):
    raw = dev.read_bytes()
    if sha256(raw).hexdigest() != DEV:
        raise ValueError("unexpected development set")
    docs = {r["id"]: r for r in json.loads(raw)}
    for label in (*docs, *NEWS):
        path = bank / (label + ".json")
        row = json.loads(path.read_bytes())
        text = row["text"]
        if label in docs:
            assert docs[label]["text"] == text
        edits = tuple(Edit(**r) for r in row["edits"])
        group = "profile" if label in PROFILE else "other" if label in docs else "news"
        yield label, group, row["summary"]["words"], text, edits


def transfer(bios):
    from research.meaning_mentions.bench import load
    for part in ("dev", "test"):
        for row in load(bios, part):
            if row["lang"] == "ru":
                yield f"s99-{row['index']}", "biographies", row["words"], row["text"], ()


def evidence(text, edits):
    p = _pieces(text)
    for ed in edits:
        rendered = apply(text, (ed,))
        for safe in (False, True):
            profile = _Profile(p, safe, SEED)
            delta = profile.delta(ed)
            assert delta is not None
            assert profile.value() ^ delta[2] == _Profile(_pieces(rendered), safe, SEED).value()


def repeats(text):
    starts = [words(s)[0] for _, s in sentences(text) if words(s)]
    return max((len(list(group)) for key, group in groupby(starts)
                if key in ("он", "она", "они")), default=0)


class Review:
    def __init__(self):
        self.pairs = []
        self.passages = {}

    def add_pairs(self, label, text, edits):
        segments = list(sentences(text))
        for idx, ed in enumerate(edits):
            i = next(i for i, (start, s) in enumerate(segments)
                     if start <= ed.start < ed.end <= start+len(s))
            off, original = segments[i]
            alternative = apply(original, (replace(ed, start=ed.start-off, end=ed.end-off),))
            previous = text[segments[max(i-3, 0)][0]:off]
            following = segments[i+1][1] if i+1 < len(segments) else ""
            self.pairs.append((dict(doc=label, index=idx, sentence=i, kind=ed.kind),
                               dict(previous=previous, first=original, second=alternative, following=following)))

    def add_passage(self, text, source):
        if text not in self.passages:
            self.passages[text] = []
        self.passages[text].append(source)

    def publish(self, folder):
        rng = Random(10801)
        rng.shuffle(self.pairs)
        pairs, answers = [], {}
        for j, (key, row) in enumerate(self.pairs):
            source = "first"
            if rng.randrange(2):
                row["first"], row["second"] = row["second"], row["first"]
                source = "second"
            name = f"P{j+1:03d}"
            pairs.append({"id": name, **row})
            answers[name] = dict(original=source, **key)
        save(folder/"blind_pairs.json", pairs)
        save(folder/"key_pairs.json", answers)
        self.publish_passages(folder)

    def publish_passages(self, folder):
        items = list(self.passages.items())
        Random(10802).shuffle(items)
        entries, answers = [], {}
        for i, (text, refs) in enumerate(items):
            name = f"T{i+1:03d}"
            answers[name] = refs
            entries.append(dict(id=name, text=text))
        save(folder/"blind_passages.json", entries)
        save(folder/"key_passages.json", answers)


def trial(label, mode, text, edits, review):
    results = []
    for key_id, key in enumerate(KEYS):
        for message in (("h", "short") if mode == "bank" else ("5", "h", "hu", "short")):
            if message == "short":
                packet = write_short(text, "h", edits, key=key)
                if packet:
                    assert tentative(packet.text, key=key) == "h"
            else:
                packet = encode(text, message, edits, key=key)
                if packet:
                    assert decode(packet.text, key=key).message == message
            if not packet:
                continue
            assert packet.text == apply(text, packet.edits)
            result = dict(key=key_id, message=message, width=packet.width, protected=packet.protected,
                          selected=[edits.index(e) for e in packet.edits],
                          subject=sum(e.kind.startswith("subject_") for e in packet.edits),
                          cost=round(sum(e.cost for e in packet.edits), 4),
                          repeats=repeats(packet.text), digest=digest(packet.text))
            results.append(result)
            if (mode == "joint" and message in ("h", "short") and key_id == 0
                    or mode == "subject" and message == "h" and key_id == 0):
                review.add_passage(packet.text, dict(doc=label, mode=mode, **result))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--bios", type=Path)
    parser.add_argument("--style", choices=("raw", "cost", "strict"), default="strict")
    args = parser.parse_args()
    digest_code = sha256(Path(subject.__file__).read_bytes()).hexdigest()
    stats = dict(module=digest_code, style=args.style,
                 keys=["SEED", "SEED/test-1", "SEED/test-2"], rows=[])
    pool = sources(args.dev, args.bank) if not args.bios else transfer(args.bios)
    review = Review()
    documents = {}
    for label, group, n, text, bank in pool:
        start = process_time()
        edits = (subject.subject_edits(text, model_dir=args.model) if args.style == "strict"
                 else subject._subject_edits(text, args.model, args.style))
        elapsed = round(1000*(process_time()-start), 3)
        evidence(text, edits)
        by_kind = Counter(e.kind for e in edits)
        base = tuple(e for e in edits if e.kind in ("subject_zero", "subject_pronoun"))
        positions = len({e.end for e in edits})
        joint = bank+edits
        modes = dict(subject=edits, joint=joint, bank=bank) if bank else dict(subject=edits)
        info = dict(id=label, group=group, words=n, text_sha256=digest(text),
                    edits_sha256=digest(json.dumps([asdict(e) for e in bank], sort_keys=True)),
                    count=len(edits), bank_count=len(bank), sites=positions, by_kind=by_kind,
                    cpu_ms=elapsed,
                    bits={k: round(estimate(text, v), 4) for k, v in modes.items()},
                    pronoun_bits=round(estimate(text, base), 4),
                    without_front=round(estimate(text, tuple(e for e in edits if not
                                            e.kind.endswith("_front"))), 4), repeats=repeats(text),
                    variants=[dict(start=e.start, end=e.end, kind=e.kind, cost=e.cost,
                                   digest=digest(e.text)[:16]) for e in edits])
        stats["rows"].append(info)
        documents[label] = text, modes
        review.add_pairs(label, text, edits)
        if group in ("profile", "other") or edits:
            review.add_passage(text, dict(doc=label, mode="original"))
        save(args.private/"edits"/(label+".json"),
             dict(text=text, edits=[asdict(e) for e in edits], combined=[asdict(e) for e in joint]))
        print(label, positions, len(edits), info["bits"], flush=True)
    review.publish(args.private)
    for info in stats["rows"]:
        text, modes = documents[info["id"]]
        info["writes"] = {name: trial(info["id"], name, text, eds, review)
                          for name, eds in modes.items()}
        print(info["id"], [Counter(x["message"] for x in results)
                           for results in info["writes"].values()], flush=True)
    review.publish_passages(args.private)
    save(args.metrics, stats)


if __name__ == "__main__":
    main()
