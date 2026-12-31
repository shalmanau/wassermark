"""S143 secondary limits and robustness. See CHECKS.md."""

from collections import Counter
import json
from pathlib import Path
import sys

from wassermark.meaning_bag import read
from wassermark.meaning_text import words

from .channel import Hex
from .measure import OLD_PROTECTED, classify, variants
from .rank import HERE, digest, inputs, web
from .search import compatible


def limits(banks, trials, length):
    codec = Hex(length)
    rows = []
    for trial in trials:
        if trial["old"] in OLD_PROTECTED:
            continue
        name, msg = trial["id"], trial["message"]
        bank = banks[name]
        width, target, edits, _ = codec.problem(bank.source, bank.edits, msg)
        info, selected = compatible(edits, target, width)
        rows.append(dict(id=name, message=msg, outside_span=trial["outside_span"],
                         found=selected is not None, search=info))
    assert len(rows) == 13
    return dict(outside=sum(r["outside_span"] for r in rows),
                impossible=sum(r["search"]["complete"] and not r["found"] for r in rows),
                unresolved=sum(not r["search"]["complete"] and not r["found"] for r in rows),
                possible=sum(r["found"] for r in rows), rows=rows)


def corrupt(text, position):
    text[position] = "вариант" if text[position] != "вариант" else "пример"


def all_old_variants(text):
    yield "retyped", " ".join(text.upper().replace("Ё", "Е").split())
    yield from variants(text)
    flat = list(words(text))
    corrupt(flat, 0)
    for k, i in enumerate((len(flat) // 2, len(flat) - 1), 2):
        corrupt(flat, i)
        yield "bare_" + str(k), " ".join(flat)


def all_old(work):
    observed = json.loads((HERE.parent / "meaning_teacher" / "web_checks.json").read_bytes())
    ref = {(r["id"], r["message"]): r for r in observed}
    profiles = [Hex(127), Hex(248)]
    changed = {str(c.length): [] for c in profiles}
    totals = Counter()
    for doc in web():
        for trial in doc["trials"]:
            if not trial["ok"]:
                continue
            name, msg = doc["id"], trial["message"]
            text = (work / "web140" / f"{name}-{msg}.txt").read_text(encoding="utf-8")
            prior = ref[name, msg]
            assert digest(text) == trial["sha256"] == prior["output"]
            for key, damaged in all_old_variants(text):
                first = read(damaged)
                status = classify(first, msg)
                if key.startswith("bare_"):
                    assert trial[key] == (status == "exact")
                if key == "retyped" or key.startswith("single_"):
                    expected = prior["retyped"] if key == "retyped" else prior["single"][int(key[-1])]
                    assert status == ("conflict" if expected == "ambiguous" else expected)
                totals[key] += 1
                for c in profiles:
                    if first != c.combined(damaged):
                        changed[str(c.length)].append([name, msg, key])
    return dict(trials=dict(totals), changed=changed)


def all_positions(banks, data):
    writer, reader = Hex(data["length"]), Hex(data["length"])
    old_counts, new_counts, flips = Counter(), Counter(), Counter()
    details = []
    for trial in data["trials"]:
        if not trial["h1"]:
            continue
        name, msg = trial["id"], trial["message"]
        packet = writer.guarded_write(banks[name], msg)
        assert digest(packet.text) == trial["sha256"]
        clean = list(words(packet.text))
        failed = []
        for i in range(len(clean)):
            flat = clean.copy()
            corrupt(flat, i)
            damaged = " ".join(flat)
            extra = reader.read(damaged)
            if extra is None or extra.message != msg:
                old_counts["absent" if extra is None else "wrong"] += 1
            else:
                old_counts["exact"] += 1
                flips[extra.flips] += 1
            status = classify(reader.combined(damaged), msg)
            new_counts[status] += 1
            if status != "exact" or extra is None or extra.message != msg:
                failed.append(i)
        details.append(dict(id=name, message=msg, positions=len(clean), failed=failed))
        print(name, msg, len(clean), failed, flush=True)
    return dict(h1=dict(old_counts), combined=dict(new_counts), flips=dict(flips), rows=details)


def run(work):
    banks = inputs(work)
    main = json.loads((HERE / "result.json").read_bytes())
    alt = json.loads((HERE / "alternative.json").read_bytes())
    counts = {str(r["length"]): limits(banks, r["trials"], r["length"]) for r in [main, alt]}
    for length, values in counts.items():
        print(length, {k: v for k, v in values.items() if k != "rows"}, flush=True)
    previous = all_old(work)
    print(previous, flush=True)
    each = all_positions(banks, main)
    return dict(limits=counts, web140=previous, positions=each)


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    (HERE / "checks.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
