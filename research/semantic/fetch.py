"""Download only the pinned public data and encoder needed for H1.

The separate DenMark and SemField code checkouts for controls are in README.md.
No source text, weights, credentials or benchmark caches are stored in Git.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request


M30K = "https://raw.githubusercontent.com/multi30k/dataset/a3d2e0d26b56f3846f66a952536ffed4e401d05a/data"
MINILM = "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
HF = "https://huggingface.co/datasets"


def retrieve(url, path, sha=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=180) as src, tmp.open("wb") as target:
            shutil.copyfileobj(src, target)
        if sha and hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected digest for {url}")
        tmp.replace(path)
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected digest for {path}")


def fetch(data, model):
    for split in ("val", "train"):
        names = [f"task1/image_splits/{split}.txt", f"task2/image_splits/{split}_images.txt"]
        names.extend(f"task1/raw/{split}.{lang}.gz" for lang in ("en", "de", "fr"))
        names.extend(f"task2/raw/{split}.{i}.en.gz" for i in range(1, 6))
        for name in names:
            retrieve(f"{M30K}/{name}", data / "multi30k/data" / name)
    for endpoint, dest, sha in (
        ("google-research-datasets/paws-x/resolve/4cd8187c404bda33cb1f62b49b001115862acf37/en/train-00000-of-00001.parquet",
         "paws/train.parquet", "0de6e8a4ba4bd88ee79c883349d112ec1ca85cda78726b59c215fab5849e49f3"),
        ("databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
         "lists/dolly.jsonl", "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"),
        ("tatsu-lab/alpaca/resolve/dce01c9b08f87459cf36a430d809084718273017/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
         "lists/alpaca.parquet", "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"),
    ):
        retrieve(f"{HF}/{endpoint}", data / dest, sha)
    for filename, sha in (
        ("onnx/model_quint8_avx2.onnx", "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"),
        ("tokenizer.json", "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"),
    ):
        retrieve(f"{MINILM}/{filename}", model / filename, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    fetch(args.data, args.model)
