"""Sample unseen sentences after locking S103. Never read gold UD annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from .census import dump
from research.meaning_constructions.transfer import FILES
from research.meaning_constructions.extra import extra
from research.meaning_constructions.transfer import select
from research.meaning_constructions.evidence import checksum

TAIGA = "dec224e1e892153a8a4c83a905d7613c4a318e3e726d96551001eecea4aba3df"


def transfer(ud, corpus, old):
    earlier = extra(ud, corpus, old) + select(ud, corpus)
    seen = {s for d in earlier + json.loads(corpus.read_bytes()) for s in d["sentences"]}
    seen.update(s for d in json.loads(old.read_bytes()) for s in d["source"])
    randomizer = random.Random(10301)
    records = []
    for (name, digest), count in zip((*FILES, ("taiga", TAIGA)), (400, 600, 200), strict=True):
        source = ud/f"ru_{name}-ud-test.conllu"
        checksum(source, digest)
        choices = []
        with source.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if not line.startswith("# text = "):
                    continue
                text = line.partition(" = ")[2].strip()
                if (text not in seen and 4 <= len(text.split()) <= 65 and text.endswith((".", "!"))
                        and re.search("[А-Яа-яЁё]", text)):
                    choices.append((i, text))
                    seen.add(text)
        selected = sorted(randomizer.sample(choices, min(count, len(choices))))
        records.append(dict(id=name, lang="ru", sentences=[s for _,s in selected],
                            line_indexes=[i for i,_ in selected], available=len(choices)))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("ud", "corpus", "old", "output"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    docs = transfer(opt.ud, opt.corpus, opt.old)
    dump(opt.output, docs)
    print(hashlib.sha256(opt.output.read_bytes()).hexdigest())
