"""Public inputs only. Never copy news or reference passages into the repository."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).parent
ORIGINS = (
    ("s70", "inline_s70", "1d5cffb889295f979979061fc96aecfd82c55ac95fa012ad242886a9c4d87803"),
    ("s65", "phrase_s65", "2550185bb753460188d3f50a68385ed52e66cdbee1af34265a74b564b2836dcf"),
)


def sentences(text):
    return [t.strip() for t in re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z0-9«])", text) if t.strip()]


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def checksum(path):
    with Path(path).open("rb") as file:
        from hashlib import file_digest
        return file_digest(file, "sha256").hexdigest()


def source_subset(text):
    parts = []
    for t in sentences(text):
        if not re.search(r"[.!?…]$", t) or len(" ".join(parts + [t]).split()) > 125:
            break
        parts.append(t)
    return parts if len(" ".join(parts).split()) >= 75 else None


def docs(src):
    for name, folder, digest in ORIGINS:
        path = HERE.parent / folder / "source.json"
        if checksum(path) != digest:
            raise ValueError("Changed public biographies")
        rows = read(path)
        if [r["id"] for r in rows] != [1,2,3,4,5,6]:
            raise ValueError("Unexpected author order")
        for r in rows[:3]:
            yield dict(doc=f"{name}-{r['id']}", sentences=sentences(r["text"]))
    import pyarrow.parquet as pq
    refs = read(HERE.parent / "transfer_s66/sources.json")
    for name in ("gazeta","sberquad"):
        path = src / (name+".parquet")
        source = refs[name]
        if checksum(path) != source["sha256"]:
            raise ValueError("Unexpected corpus")
        source_data = pq.ParquetFile(path)
        i = -1
        for batch in source_data.iter_batches(columns=[source["column"]], batch_size=128, use_threads=False):
            for text in batch.column(0).to_pylist():
                i += 1
                parts = source_subset(text)
                if parts:
                    break
            else:
                continue
            yield dict(doc=f"{name}-{i}", sentences=parts)
            break
        else:
            raise ValueError("No matching rows")


def public_info(d):
    text = " ".join(d["sentences"])
    return dict(doc=d["doc"], sha256=sha256(text.encode()).hexdigest(),
                whitespace_words=len(text.split()), n_sentences=len(d["sentences"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpora", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Store source packets outside the repository")
    data = list(docs(args.corpora))
    save(args.out, data)
    for d in data:
        print(public_info(d))
