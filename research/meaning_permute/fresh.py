"""Next eight complete Wikinews articles per language, after S84 and S84-R2."""
import argparse
import hashlib
import json
from pathlib import Path

from research.abstract_s84 import corpus
from research.meaning_syntax.directed import S84_R2
from research.meaning_syntax.pilot import S84


def next_docs(work, snapshot):
    seen = set()
    for name, digest in (("corpus.json", S84), ("check.json", S84_R2)):
        data = (work / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unrecognized {name}")
        for d in json.loads(data):
            seen.update((d["id"], d["url"], tuple(d.get("sentences") or d["source"])))
    with snapshot.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != corpus.SHA:
            raise ValueError("Unexpected Wikinews snapshot")
    groups = {"ru": [], "en": []}
    with snapshot.open("rb") as stream:
        for i, line in enumerate(stream):
            d = json.loads(line)
            lang = d["lang"]
            key = f"{lang}-{i}"
            if (lang not in groups or len(groups[lang]) == 8 or i in corpus.S75
                    or key in seen or d["url"] in seen):
                continue
            sentences = corpus.split(d["text"])
            if not 16 <= len(sentences) <= 32 or tuple(sentences) in seen:
                continue
            seen.update((key, d["url"], tuple(sentences)))
            groups[lang].append(dict(id=key, lang=lang, url=d["url"], sentences=sentences))
            if all(len(group) == 8 for group in groups.values()):
                break
    if not all(len(group) == 8 for group in groups.values()):
        raise ValueError("Missing selected documents")
    return groups["ru"] + groups["en"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("s84", type=Path)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    docs = next_docs(args.s84, args.snapshot)
    args.target.write_text(json.dumps(docs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print([d["id"] for d in docs])
    print(hashlib.sha256(args.target.read_bytes()).hexdigest())
