"""Select one length from ranks before using any hidden numbers."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from research.meaning_studio.frozen import docs
from wassermark.meaning_editor import upper_bound
from wassermark.meaning_provider import proposals
from wassermark.meaning_select import capacity
from .channel import Hex, span

HERE = Path(__file__).parent


def digest(s):
    return sha256(s.encode("utf-8")).hexdigest()


def web():
    return json.loads((HERE.parent / "meaning_teacher/web.json").read_text(encoding="utf-8"))


def inputs(work):
    index = {r["id"]: r for r in web() if r["group"] == "long"}
    assert len(index) == 6
    banks = {}
    for d in docs(work):
        if d["paragraphs"] != 9:
            continue
        name, s = d["id"], d["text"]
        raw = (work / "teacher-long" / (name + ".json")).read_bytes()
        assert digest(s) == index[name]["source"]
        assert sha256(raw).hexdigest() == index[name]["edits"]
        banks[name] = proposals(s, raw)
    assert set(banks) == set(index)
    return banks


def profile(length, banks):
    codec = Hex(length)
    rows = []
    for name, bank in banks.items():
        choices, _ = codec.options(bank.source, bank.edits)
        rank = span(o.delta for o in choices).rank
        rows.append(dict(id=name, supplied=bank.total, kept=len(bank.edits), effective=len(choices),
                         room=round(upper_bound(bank.edits), 3), paths=round(capacity(choices), 3),
                         rank=rank, full=rank == codec.width))
    return dict(length=length, width=codec.width, full=sum(r["full"] for r in rows), rows=rows)


def choose(banks):
    attempts = [profile(127, banks)]
    if attempts[0]["full"] < 4:
        attempts.append(profile(248, banks))
    return dict(attempts=attempts, selected=attempts[-1]["length"])


if __name__ == "__main__":
    result = choose(inputs(Path(sys.argv[1])))
    print(json.dumps(result, indent=2))
    (HERE / "rank.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
