"""Rebuild S96 from raw UD test texts. Do not feed gold parses to the writer."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from research.meaning_syntax.pilot import S84

FILES = (
    ("gsd", "f26e022329162a1c6306f76644d06f770f1572501755421165387137fe63138d"),
    ("syntagrus", "2fbeff3006a99ac5e36d74443e7fe66073a7f5d09aa2473bf1d5f3260144324b"),
)


def select(source, corpus):
    original = corpus.read_bytes()
    if hashlib.sha256(original).hexdigest() != S84:
        raise ValueError("Unexpected S84")
    seen = {s for doc in json.loads(original) for s in doc["sentences"]}
    docs = []
    for key, digest in FILES:
        path = source/f"ru_{key}-ud-test.conllu"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {path}")
        ids, samples = [], []
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if not line.startswith("# text = "):
                    continue
                text = line.partition(" = ")[2].strip()
                if (text not in seen and 4 <= len(text.split()) <= 65 and text.endswith((".", "!"))
                        and re.search("[А-Яа-яЁё]", text)):
                    seen.add(text)
                    samples.append(text)
                    ids.append(i)
                if len(samples) == 150:
                    break
        if len(samples) != 150:
            raise ValueError(f"Insufficient eligible sentences in {key}")
        docs.append(dict(id=key, lang="ru", sentences=samples, line_indexes=ids))
    return docs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "output"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    docs = select(opt.source, opt.corpus)
    opt.output.write_text(json.dumps(docs, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(hashlib.sha256(opt.output.read_bytes()).hexdigest())
