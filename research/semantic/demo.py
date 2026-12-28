"""Generate and independently validate the static astronomy demo.

The browser receives only inner products and a compressed rank table.
It recomputes all three marks, normalized scores, and the three tests locally.
Requires Node.js for the cross-check. No Node packages are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from wassermark.minilm import MiniLM
from wassermark import fractional
from wassermark.assignment import slot_key
from wassermark.assignment import Plan, assign_items, calibrated_pvalue, slot_scores
from wassermark.semantic import detect_order, order_key, watermark_order
from wassermark.smooth import smooth_key, smooth_log, smooth_reference

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent.parent / "docs/demo"
PROFILE, DRAWS, SIM_SEED = "ma1", 19_999, 37_001


def payload(model):
    source = json.loads((HERE / "demo_cards.json").read_text())
    cards, seed = source["cards"], source["seed"]
    assert seed == 2027 and len(cards) == 12
    assert all(len(item) == len(source["variants"]) for item in cards)
    enc = MiniLM(model)
    x = np.stack([enc.encode(t) for item in cards for t in item]).astype(float)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    n, d = len(cards), x.shape[1]
    g = order_key(seed, d)
    key = smooth_key(seed, n, d, PROFILE)
    # The first column holds the scalar H1 feature, the rest H5b slots.
    projection = x @ np.vstack([g, key]).T
    # Keep every achievable p up to 1% and 0.5 pp bins elsewhere. At
    # score > sorted_null[-r], conservative MC p is at most r/(draws+1).
    ranks = list(range(1, 201)) + list(range(300, DRAWS + 1, 100))
    references = {
        m: smooth_reference(m, n, PROFILE, draws=DRAWS, seed=SIM_SEED)
        for m in range(2, n + 1)
    }
    cutoffs = {m: ref[-np.array(ranks)].tolist() for m, ref in references.items()}
    plan = Plan()
    data = {
        "relative": (x @ slot_key(seed,6,d).T).tolist(),
        **source, "gram": (x @ x.T).tolist(), "projection": projection.tolist(),
        "draws": DRAWS, "ranks": ranks, "cutoffs": cutoffs,
        "tau": plan.tau, "skips": plan.extra_skips, "ratio": plan.skip_ratio,
    }
    return data, x, g, key, references


def validate(data, x, g, key, references, script):
    """Compare the JS implementation with Python's SVD, Hungarian and DP."""
    n, variants = len(data["cards"]), len(data["variants"])
    base = x[::variants]
    u6 = slot_key(data["seed"],6,x.shape[1])
    orders = {
        "original": np.arange(n).tolist(),
        "h1": watermark_order(base, g).tolist(),
        "h5": assign_items(base, key).tolist(),
        "h8": fractional.mark(base,u6).tolist(),
    }
    rng = np.random.default_rng(20261228)
    cases = []
    for order in orders.values():
        for variant in range(variants):
            for m in (12, 9):
                cases.append([i * variants + variant for i in order[:m]])
    for m in range(2, n + 1):
        for _ in range(30):
            cases.append((rng.permutation(n)[:m] * variants + rng.integers(variants, size=m)).tolist())
    # Include exact equality at stored boundaries in the tail test.
    ties = [(m, float(ref[-r])) for m, ref in references.items() for r in (1, 20, 200, 300, 19900)]
    node = """
    const fs = require('node:fs');
    const {data, cases, ties} = JSON.parse(fs.readFileSync(0,'utf8'));
    const wm = require(process.argv[1]);
    const orders = wm.orders(data);
    const results = cases.map(ids => wm.detect(data, ids));
    const bounds = ties.map(([m,score]) => wm.interval(data,m,score));
    process.stdout.write(JSON.stringify({orders, results, bounds}));
    """
    output = subprocess.run(
        ["node", "-e", node, str(script.resolve())], check=True, text=True, capture_output=True,
        input=json.dumps({"data": data, "cases": cases, "ties": ties}),
    )
    check = json.loads(output.stdout)
    assert orders == check["orders"], "Different marked orders"
    max_error = max_z8 = max_p8 = max_matrix = 0.0
    exact_h5 = 0

    def bounds(m, score, interval):
        p = float(calibrated_pvalue(score, references[m]))
        lo, hi = interval
        assert lo <= p <= hi and hi - lo <= 0.005, (p, interval)
        if p <= 0.01:
            assert lo == p == hi, (p, interval)
        for alpha in (0.01, 0.001):
            assert (hi <= alpha) == (p <= alpha)
        return lo == hi

    for ids, result in zip(cases, check["results"], strict=True):
        observed = x[ids]
        truth = detect_order(observed, g)
        assert truth.valid and truth.inversions == result["inversions"]
        assert truth.pvalue == result["p1"]
        h8 = fractional.detect(observed,u6)
        vote = np.asarray(result.pop("votes"))
        c = fractional.position_map(len(ids),len(u6))
        c -= c.mean(axis=0)
        expected = fractional.represent(observed) @ u6.T @ c.T / np.linalg.norm(c)
        max_matrix = max(max_matrix,float(np.max(np.abs(vote-expected))))
        max_z8 = max(max_z8,abs(result["z8"]-h8.z))
        max_p8 = max(max_p8,abs(result["p8"]-h8.pvalue))
        assert max_matrix < 1.e-10 and max_z8 < 1.e-10 and max_p8 < 1.e-12
        for alpha in (0.01,0.001):
            assert (h8.pvalue <= alpha)==(result["p8"] <= alpha)
        score = float(smooth_log(slot_scores(observed, key), PROFILE))
        error = abs(result["logE"] - score)
        assert error < 1e-8, (ids, score, result)
        max_error = max(max_error, error)
        exact_h5 += bounds(len(ids), score, result["p5"])
    for (m, score), interval in zip(ties, check["bounds"], strict=True):
        bounds(m, score, interval)
    return {
        "cases": len(cases), "exact_h5_ranks": exact_h5, "boundary_ties": len(ties),
        "max_absolute_log_e_error": max_error, "orders_match": True,
        "max_h8_z_error": max_z8, "max_h8_p_error": max_p8, "max_h8_vote_error": max_matrix,
        "clean_h8": check["results"][24], "ru_h8": check["results"][26],
        "be_h8": check["results"][28], "paraphrase_h8": check["results"][30],
        "clean_h5": check["results"][16], "ru_h5": check["results"][18],
        "be_h5": check["results"][20], "paraphrase_h5": check["results"][22],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DOCS / "data.js")
    parser.add_argument("--script", type=Path, default=DOCS / "math.js")
    parser.add_argument("--report", type=Path, default=HERE / "results/demo_check.json")
    parser.add_argument("--build-only", action="store_true", help="skip the Node.js cross-check")
    args = parser.parse_args()
    values = payload(args.model)
    data = values[0]
    if not args.build_only:
        report = validate(*values, args.script)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    args.output.write_text("// Generated by research/semantic/demo.py\nglobalThis.DEMO = " + serialized + ";\n")


if __name__ == "__main__":
    main()
