"""C3d: explicit accounting across real answers, without accessing source texts."""
import json
from pathlib import Path

from research.prose_accumulation import six


def test_six_report_matches_per_question_selection_and_gate():
    report = json.loads(Path(six.__file__).with_name("six_results.json").read_bytes())
    rows = report["per_question"]
    assert tuple(row["question"] for row in rows) == six.IDS
    assert report["n"] == len(rows) * six.DRAWS
    for feature in six.FEATURES:
        for prior in six.PRIOR:
            pooled = six.collect(rows, feature, prior)
            assert report["stats"][feature][prior] == pooled
            for row in rows:
                methods = row[feature][prior]["policies"]
                for name in ("Residual", "Narrow"):
                    assert methods[name]["law"]["within"]
                    for alpha in map(str, six.ALPHAS):
                        by_max = methods["Max"]["rates"][alpha]
                        rates = methods[name]["rates"][alpha]
                        for item in ("clean", "joint_p1", "joint_p2"):
                            assert rates[item] == by_max[item]
            assert abs(pooled["Residual"]["extra"] - .5) < .01
            assert abs(pooled["Narrow"]["extra"] - .06) < .01
    main = report["stats"]["Slope"]["unequal"]
    r, c = [main[name]["rates"]["0.01"] for name in ("Residual", "Race")]
    n = report["n"]
    assert report["gate"] == dict(clean=r["clean"] >= n*.025, first=r["p1"] >= n*.015,
                                  joint_first=r["joint_p1"] >= n*.008,
                                  margin=r["joint_p1"] - c["joint_p1"] >= n*.002)
