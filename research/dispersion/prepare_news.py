"""Generate H4.2 features without writing raw AG News text to the repo."""

from pathlib import Path
import argparse
import json

import numpy as np

from research.methods.news import embed, select
from wassermark.evaluation import assert_disjoint_sources


def prepare(csv_path, model_dir, work):
    groups, rejected = select(csv_path, (1, 4), 19680, 82180)
    rows = groups[1] + groups[4]
    split_ids = {
        f"{c}_{name}": [r[0] for r in part]
        for c, group in groups.items()
        for name, part in (("calibration", group[:12000]), ("test", group[12000:]))
    }
    assert_disjoint_sources(**split_ids)
    if len(set(r[0] for r in rows)) != len(rows):
        raise ValueError("duplicate source within a split")
    x, digest = embed([r[1] for r in rows], model_dir, work / "all_titles.npz")
    x = x.reshape(2, 19680, 384)
    metadata = {
        "rejected": rejected,
        "cache_digest": digest,
        "n_rows": len(rows),
        "n_unique_row_ids": len(set(r[0] for r in rows)),
    }
    np.savez(
        work / "news.npz",
        calibration=x[:, :12000].reshape(2, 1000, 12, 384),
        test=x[:, 12000:].reshape(2, 160, 12, 4, 384),
        metadata=json.dumps(metadata),
    )
    print(metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    prepare(args.csv, args.model, args.work)
