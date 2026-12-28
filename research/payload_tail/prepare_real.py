"""P9b. Recreate, check and cache the preregistered synthetic calibration."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from research.payload_tail import readers as r


def load(directory, m):
    with np.load(directory / f"cal-{m}.npz", allow_pickle=False) as data:
        params = [r.Quadratic(*[data[f"{i}_{k}"] for k in r.Quadratic.__annotations__])
                  for i in range(len(r.EDITS[m]))]
        ref = data["sorted"]
        elapsed = float(data["elapsed"])
    if ref.shape != (r.CALIBRATION, 2) or not np.all(np.diff(ref, axis=0) >= 0):
        raise ValueError("unexpected calibration table")
    return params, ref, elapsed


def verify(m, ref):
    source = json.loads((Path(__file__).parent / f"synthetic{m}.json").read_text())
    target = np.array([[source["null"][str(a)][method]["threshold"] for a in r.A]
                       for method in ("Q", "D")])
    np.testing.assert_allclose(r.thresholds(ref), target, atol=1e-10, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    for m in r.EDITS:
        start = process_time()
        params = r.train(m)
        ref = r.calibrated(m, params)
        elapsed = process_time() - start
        verify(m, ref)
        out = {f"{i}_{k}":getattr(f, k) for i, f in enumerate(params) for k in r.Quadratic.__annotations__}
        np.savez(args.cache / f"cal-{m}.npz", sorted=ref, elapsed=elapsed, **out)
        print(m, elapsed, flush=True)


if __name__ == "__main__":
    main()
