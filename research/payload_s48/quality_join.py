"""Descriptive S49 joint rates with the original grader conjunction."""
import json
from pathlib import Path


def summarize(rows, ratings, expected=48):
    assert set(ratings) == {"1", "2"}
    assert len(rows) == len({row["file"] for row in rows}) == expected
    names = {row["file"].removesuffix(".npz") for row in rows}
    assert all(set(r["rows"]) == names for r in ratings.values())
    result = []
    for group in sorted({r["group"] for r in rows}):
        for leg in ("all", "range"):
            selected = [r for r in rows if r["group"] == group
                        and (leg == "all" or 70 <= r["words"] <= 200)]
            passed = [r for r in selected if all(
                v["rows"][r["file"].removesuffix(".npz")]["marks"] == "11111"
                for v in ratings.values())]
            joint = {f"{b}_{level}": sum(r["results"]["full"]["C"][f"{b}_{level}"]["robust_low"]
                                        for r in passed) / len(selected)
                     for b in (8, 16) for level in (.01, .001)}
            result.append(dict(group=group, leg=leg, n=len(selected), passed=len(passed), joint=joint))
    return result


if __name__ == "__main__":
    folder = Path(__file__).parent
    for label, expected in (("ar4", 48), ("paired", 24)):
        scores = json.loads((folder/f"{label}.json").read_text())
        grades = json.loads((folder.parent/"trace_s49"/f"quality_{label}.json").read_text())
        packed = summarize(scores["rows"], grades, expected)
        (folder/f"{label}_joint.json").write_text(json.dumps(packed, indent=2)+"\n")
