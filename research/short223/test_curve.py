import json
from pathlib import Path
from statistics import median


def test_minima_match_prefixes():
    data = json.loads(Path(__file__).with_name("curve.json").read_bytes())
    reductions = []
    for row in data:
        for name in ("base", "extra"):
            g = row[name]
            for k, full in [("8", 256), ("checked", 256), ("16", 65536)]:
                values = [v["words"] for v in g["cases"] if v[k] == full]
                assert g[k] == min(values, default=None)
        a, b = [row[name]["checked"] for name in ("base", "extra")]
        assert bool(a) == bool(b)
        if a:
            reductions.append(a - b)
    assert len(data) == 20 and len(reductions) == 14
    assert min(reductions) > 0 and median(reductions) == 74.5
    assert min(r["extra"]["checked"] or 1001 for r in data) == 421
