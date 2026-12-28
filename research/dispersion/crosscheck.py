"""Cross-check controls against the specified, trusted SemField checkout."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from wassermark.dispersion import analytic_pvalue, select, span_energy

COMMIT = "de17d042a090178bb09769a24adef9551292e8bf"


def load(path):
    name = f"reference_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(root):
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if rev != COMMIT:
        raise ValueError(f"expected SemField revision {COMMIT}, got {rev}")
    sf = load(root / "semfield/semfield.py")
    maps = load(root / "semfield/semfield_kernels.py")
    rng = np.random.default_rng(4137)
    errors = []
    compared = 0
    for _ in range(64):
        x = rng.normal(size=(12, 4, 96))
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        g = rng.normal(size=96)
        kernel = maps.SpanResidualLinearSphericalFeatures(96)
        selected = select(x, g, "innovation_residual")
        history = []
        for row, index in zip(x, selected, strict=True):
            projected = kernel.transform_candidates(row, history)
            reference = np.array([sf.innovation_span_scores([v], g)[0] for v in projected])
            np.testing.assert_equal(index, reference.argmax())
            history.append(row[index])
            compared += 1
        doc = np.stack(history)
        q, _ = span_energy(doc, g, center=False)
        np.testing.assert_allclose(q, sf.innovation_span_scores(doc, g)[0], rtol=1e-12)
        for method, function in (
            ("semfield", sf.field_statistic),
            ("semfield_pl", sf.two_sided_field_statistic),
        ):
            p = function(doc, g).analytic_pvalue
            errors.append(abs(p - analytic_pvalue(doc, g, method)))
    if max(errors) > 1e-12:
        raise AssertionError("analytical p-values disagree")
    return {
        "semfield_commit": rev,
        "decisions_checked": compared,
        "uncentered_span_scores_checked": 64,
        "gaussian_p_checked": len(errors),
        "largest_absolute_p_error": max(errors),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkout)
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
