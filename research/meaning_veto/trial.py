"""Can the author keep all marked original spans, still sending the same message?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.meaning_fluency.measure import records
from research.meaning_native.experiment import Receiver, trials
from research.meaning_native.panels import emit
from wassermark.meaning_native import outside, prepare, write
from wassermark.meaning_protocol import recover
from wassermark.meaning_text import Edit, apply


def run(folder, source, panels, report, *, letters=False):
    if letters:
        from research.meaning_letters.run import letters as workload
    else:
        workload = trials
    reader = Receiver()
    output = {"major": {}, "any": {}}
    try:
        for i, t, edits, labels in records(folder, source, panels):
            if not any(labels):
                continue
            initial = (folder / (i + ".raw0.txt")).read_text()
            message = recover(initial).message
            assert message == dict(workload(i))["raw0"]
            pool = json.loads((folder / (i + ".bank")).read_bytes())
            bank = prepare(t, [Edit(**e) for group in pool.values() for e in group])
            for grade, threshold in (("major", 2), ("any", 1)):
                keep = [(e.start, e.end) for e, h in zip(edits, labels, strict=True) if h >= threshold]
                if not keep:
                    continue
                q = write(t, message, outside(bank, keep, text=t))
                result = {"original": len(edits), "protected": len(keep), "success": bool(q)}
                if q:
                    assert apply(t, q.edits) == q.text and initial != q.text
                    for a, b in keep:
                        shift = sum(len(e.text) - (e.end - e.start) for e in q.edits if e.end <= a)
                        assert t[a:b] == q.text[a + shift : b + shift]
                    verify = reader.verify(q.text, message)
                    assert verify["copy"]["exact"] and verify["retyped"]["exact"]
                    result.update(new_edits=len(q.edits), method=verify["copy"]["method"])
                output[grade][i] = result
    finally:
        reader.close()
    emit(report, output)
    for k, cases in output.items():
        print(k, sum(r["success"] for r in cases.values()), "of", len(cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "source", "panels", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--letters", action="store_true")
    run(**vars(p.parse_args()))
