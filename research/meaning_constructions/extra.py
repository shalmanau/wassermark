"""Post-hoc sensitivity to the date-rich beginning of SynTagRus."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from .transfer import select
from research.meaning_syntax.directed import S84_R2


def extra(directory, s84, old):
    known = select(directory, s84)
    raw = old.read_bytes()
    if hashlib.sha256(raw).hexdigest() != S84_R2:
        raise ValueError("Unexpected S84-R2")
    seen = {s for doc in known + json.loads(s84.read_bytes()) for s in doc["sentences"]}
    seen.update(s for doc in json.loads(raw) for s in doc["source"])
    choices = []
    with (directory / "ru_syntagrus-ud-test.conllu").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if not line.startswith("# text = "):
                continue
            text = line.partition(" = ")[2].strip()
            if (text not in seen and 4 <= len(text.split()) <= 65 and text.endswith((".", "!"))
                    and re.search("[А-Яа-яЁё]", text)):
                choices.append((i, text))
                seen.add(text)
    sample = sorted(random.Random(9602).sample(choices, 500))
    return [dict(id="extra", lang="ru", sentences=[s for _, s in sample],
                 line_indexes=[i for i, _ in sample])]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "old", "output"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    docs = extra(opt.source, opt.corpus, opt.old)
    opt.output.write_text(json.dumps(docs, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(hashlib.sha256(opt.output.read_bytes()).hexdigest())
