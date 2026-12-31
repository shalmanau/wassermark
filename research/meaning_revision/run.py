"""One author revision, with the original and revised outputs reviewed blind."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.meaning_fluency.measure import records
from research.meaning_native.experiment import Receiver
from research.meaning_native.outcomes import compare, reviewed
from research.meaning_native.panels import emit, generate
from research.meaning_precision.confirmation import messages
from wassermark.meaning_native import outside, prepare, write
from wassermark.meaning_protocol import recover
from wassermark.meaning_text import Edit, apply


def dump(path, values):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values))


def run(local, source, russian, panels, dest):
    dest.mkdir(exist_ok=False, parents=True)
    for folder in ("before", "after"):
        (dest / folder).mkdir()
    receiver = Receiver()
    all_cases, originals, metrics = [], [], []
    try:
        for folder, arm, kind in ((local, "local", "raw0"), (russian, "comparison", "ru")):
            for i, t, bank, flags in records(folder, source, panels, arm):
                level = max(flags)
                if not level:
                    continue
                keep = [(e.start, e.end) for e, h in zip(bank, flags, strict=True) if h == level]
                initial = (folder / f"{i}.raw0.txt").read_text()
                message = recover(initial).message
                assert message == dict(messages(i))[kind]
                raw = json.loads((local / f"{i}.bank").read_bytes())
                edits = prepare(t, [Edit(**e) for group in raw.values() for e in group])
                new = write(t, message, outside(edits, keep, text=t))
                result = dict(id=i, kind=kind, level=level, changes=len(bank), preserve=keep,
                              replaced=bool(new and new.text != initial))
                all_cases.append(result)
                if not result["replaced"]:
                    continue
                assert apply(t, new.edits) == new.text
                for a, b in keep:
                    shift = sum(len(e.text) - (e.end - e.start) for e in new.edits if e.end <= a)
                    assert t[a:b] == new.text[a + shift:b + shift]
                verify = receiver.verify(new.text, message)
                assert verify["copy"]["exact"] and verify["retyped"]["exact"]
                result.update(new_edits=len(new.edits), projection=verify["copy"]["method"])
                label = f"{i}-{kind}"
                for role, value in (("after", new.text), ("before", initial)):
                    (dest / role / f"{label}.raw0.txt").write_text(value)
                metrics.append(dict(id=label, trials=dict(raw0=dict(ok=True))))
                originals.append(dict(id=label, text=t))
    finally:
        receiver.close()
    emit(dest / "cases.json", all_cases)
    for kind in ("raw0", "ru"):
        rec = [r for r in all_cases if r["kind"] == kind]
        for level in (1, 2):
            subset = [r for r in rec if r["level"] == level]
            print(kind, level, sum(r["replaced"] for r in subset), len(subset))
    if not metrics:
        return
    dump(dest / "source.jsonl", originals)
    for role in ("before", "after"):
        dump(dest / role / "metrics.jsonl", metrics)
    generate(dest / "source.jsonl", dest / "after", dest / "before", dest / "panels",
             seed=187013, peer=True)


def summarize(cases, panels, report):
    labels = [r["id"] + "-" + r["kind"] for r in json.loads(cases.read_bytes()) if r["replaced"]]
    results = {"local": "after veto", "comparison": "first version", "separate": {}}
    reviewed([dict(id=i, trials=dict(raw0=dict(ok=True))) for i in labels],
             [dict(id=i, clean=True) for i in labels], panels, results)
    for kind in ("raw0", "ru"):
        results["separate"][kind] = {}
        for tag in ("passable", "clean"):
            a, b = [{i: results["review"][arm]["decisions"][i][tag] for i in labels
                     if i.endswith("-" + kind)} for arm in ("local", "comparison")]
            out = dict(n=len(a), before=sum(b.values()), after=sum(a.values()), paired=compare(a, b))
            print(kind, tag, out)
            results["separate"][kind][tag] = out
    emit(report, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(dest="action", required=True)
    make = q.add_parser("produce")
    for key in ("local", "source", "russian", "panels", "dest"):
        make.add_argument(key, type=Path)
    reduce = q.add_parser("report")
    for key in ("cases", "panels", "report"):
        reduce.add_argument(key, type=Path)
    opts = vars(p.parse_args())
    (run if opts.pop("action") == "produce" else summarize)(**opts)
