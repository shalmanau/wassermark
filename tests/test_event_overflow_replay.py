"""S40 archival consistency, requiring neither model nor tokenizer files."""
from collections import Counter
import json
from pathlib import Path


def test_strict_replay_denominators_and_domain():
    folder = Path(__file__).resolve().parents[1] / "research" / "event_overflow"
    ref = json.loads((folder/"external.json").read_bytes())["records"]
    saved = json.loads((folder/"strict_replay.json").read_bytes())
    observed = {r["id"]:r["outcomes"] for r in saved["records"]}
    assert sorted(observed) == list(range(160)) and len(ref) == 160
    assert saved["outcome_fields"] == ["state","reason","protected"]
    for column, (level,method) in enumerate(saved["record_order"]):
        counts = Counter()
        for row in ref:
            state, reason, protected = observed[row["id"]][column]
            full = row["shape"][2]==4
            active = reason in ("previous","extra","agreement","two-orders","channels-disagree")
            assert protected == (row["marked"] and active and full and row["core"]==2)
            if protected:
                assert state == "correct"
            if active:
                counts["active" if row["marked"] else "active_controls"] += 1
            if row["marked"]:
                counts[state] += 1
                if row["states"][str(level)]["R10c+S37"] == "correct" and state!="correct":
                    assert not active
                    counts["outside"] += 1
            else:
                assert state=="quiet"
        assert not counts["wrong"]
        assert counts["active_controls"] == 10 and counts["outside"] == 27
        assert (counts["active"],counts["correct"]) == {"S40":(32,20), "S40+":(34,21)}[method]
