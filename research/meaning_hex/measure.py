"""Reproduce the S140 comparison locally. Only text reaches the readers."""

from collections import Counter
import json
from pathlib import Path
import sys

from research.meaning_length.bench import messages
from wassermark.meaning_bag import read, Reading
from wassermark.meaning_protocol import Conflict
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import WORD_RE, words
from .channel import Hex, span
from .rank import HERE, choose, digest, inputs, web

OLD_PROTECTED = {"A", "E1"}


def classify(result, message):
    if result is None:
        return "absent"
    if isinstance(result, Conflict):
        return "conflict"
    if result.tentative:
        return "tentative"
    return "exact" if result.message == message else "wrong"


def variants(text):
    matches = list(WORD_RE.finditer(text))
    for j, i in enumerate((0, len(matches) // 2, len(matches) - 1)):
        m = matches[i]
        word = "случай" if m[0].lower() == "пример" else "пример"
        yield "single_" + str(j), text[:m.start()] + word + text[m.end():]
    flat = list(words(text))
    yield "bare", " ".join(flat)
    flat[0] = "вариант" if flat[0] != "вариант" else "пример"
    yield "bare_1", " ".join(flat)


def score(text, msg, reader):
    return {k: classify(reader(s), msg) for k, s in variants(text)}


def baseline(work, codec):
    """Check all clean S140 outputs in addition to the 30 target attempts."""
    rows = []
    for doc in web():
        for trial in doc["trials"]:
            if not trial["ok"]:
                continue
            name, msg = doc["id"], trial["message"]
            text = (work / "web140" / f"{name}-{msg}.txt").read_text(encoding="utf-8")
            assert digest(text) == trial["sha256"]
            original = read(text)
            assert isinstance(original, Found) and original.message == msg
            assert not original.tentative and not original.corrected
            combined = codec.combined(text)
            item = dict(id=name, message=msg, method=original.method,
                        h1_seen=bool(codec.read(text)), combined=classify(combined, msg),
                        unchanged=combined == original)
            if len(msg) == 16:
                old_score = score(text, msg, read)
                assert (old_score["bare_1"] == "exact") == trial["bare_1"]
                item.update(old_score=old_score, combined_score=score(text, msg, codec.combined))
            rows.append(item)
    return rows


def trial(name, bank, msg, codec, reader, old):
    width, target, edits, _ = codec.problem(bank.source, bank.edits, msg)
    outside = bool(span(opt.delta for opt in edits).reduce(target)[0])
    item = dict(id=name, message=msg, old=old["method"] if old else "refused",
                width=width, outside_span=outside, h1=False)
    packet = codec.guarded_write(bank, msg)
    if packet is None:
        item["reason"] = "outside_span" if outside else "no_verified_selection"
        return item
    assert not outside
    text = packet.text
    assert reader.read(text) == Reading(msg, 0)
    assert classify(reader.combined(text), msg) == "exact"
    legacy = classify(read(text), msg)
    perturbations = score(text, msg, reader.combined)
    for _, s in variants(text):
        result = reader.read(s)
        assert result and result.message == msg and result.flips <= 2
    item.update(h1=True, sha256=digest(text), edits=len(packet.edits),
                legacy=legacy, combined_score=perturbations,
                all_exact=all(r == "exact" for r in perturbations.values()))
    return item


def summarize(rows, before):
    protected = [r for r in rows if r["old"] in OLD_PROTECTED]
    new = [r for r in rows if r["h1"]]
    extra = [r for r in new if r["old"] not in OLD_PROTECTED]
    old = [r for r in before if len(r["message"]) == 16]
    assert len(rows) == 30 and len(protected) == 17 and sum(r["old"] == "E1" for r in rows) == 10
    return dict(total=len(rows), old_methods=dict(Counter(r["old"] for r in rows)),
                old_trials_passing_all=sum(all(s == "exact" for s in r["old_score"].values()) for r in old),
                h1=len(new), passing_all=sum(r["all_exact"] for r in new),
                h1_or_e1=sum(r["h1"] or r["old"] == "E1" for r in rows),
                added=len(extra), added_passing_all=sum(r["all_exact"] for r in extra),
                combined_protected=len(protected) + len(extra),
                upper_extra=sum(r["old"] not in OLD_PROTECTED and not r["outside_span"] for r in rows),
                refusals=dict(Counter(r["reason"] for r in rows if not r["h1"])),
                s140_verified=len(before), s140_unchanged=sum(r["unchanged"] for r in before),
                s140_seen_by_h1=sum(r["h1_seen"] for r in before),
                old_changed_decisions=sum(r["old_score"] != r["combined_score"] for r in old))


def run(work):
    banks = inputs(work)
    selection = choose(banks)
    assert json.loads((HERE / "rank.json").read_text()) == selection
    length = selection["selected"]
    codec, reader = Hex(length), Hex(length)
    numbers = tuple(messages())[-5:]
    before = baseline(work, reader)
    previous = {(r["id"], r["message"]): r for r in before}
    rows = []
    for name, bank in banks.items():
        for msg in numbers:
            old = previous.get((name, msg))
            current = trial(name, bank, msg, codec, reader, old)
            rows.append(current)
            print(name, msg, current["old"], current.get("reason", "H1"), flush=True)
    summary = summarize(rows, before)
    print(summary)
    return dict(length=length, summary=summary, trials=rows, web140=before)


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    (HERE / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
