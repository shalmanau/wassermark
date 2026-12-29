"""S64d. External Turkish lexical projection on the same numeric / colour / shape tapes."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import resource
import time

from . import code as c
from . import panel
from . import tasks as t
from . import trial as u

COUNTS = ("iki", "üç", "dört", "beş")
COLORS = ("kırmızı", "yeşil", "mavi", "sarı")
NAMES = ("daire", "kare", "üçgen", "yıldız")
DOT = str.maketrans("İI", "iı")


def forms(noun):
    """Singular/plural nominative, accusative, genitive, dative, locative,
    ablative and instrumental for the limited consonant/vowel endings below."""
    vowels = "aeıioöuü"
    z = next(c for c in reversed(noun) if c in vowels)
    low = "e" if z in "eiöü" else "a"
    for base in (noun, noun+"l"+low+"r"):
        z = next(c for c in reversed(base) if c in vowels)
        high = dict(zip("aeıioöuü", "ıiıiuüuü"))[z]
        vowel = base[-1] in vowels
        y = "y" if vowel else ""
        n = "n" if vowel else ""
        d = "t" if base[-1] in "fstkçşhp" else "d"
        stem = {"yuvarlak": "yuvarlağ", "dört": "dörd"}.get(base, base)
        yield from (base, stem+y+high, stem+n+high+"n", stem+y+low, base+d+low,
                    base+d+low+"n", base+y+"l"+low)


def _lexicon():
    table = {}
    for i, word in enumerate(COUNTS):
        table[str(i+2)] = (0, i)
    for role, names in enumerate((COUNTS, COLORS, NAMES)):
        for i, x in enumerate(names):
            for word in forms(x):
                assert table.setdefault(word, (role, i)) == (role, i)
    for i, noun in ((0, "çember"), (0, "halka"), (0, "yuvarlak")):
        for word in forms(noun):
            assert table.setdefault(word, (2, i)) == (2, i)
    return table


LEXICON = _lexicon()


def find(text):
    if not isinstance(text, str) or len(text) > 16000:
        raise c.Refusal("Недопустимый размер текста")
    for x in t.TOKEN.finditer(text):
        role = LEXICON.get(x.group().translate(DOT).casefold())
        if role is not None:
            yield t.Hit(x.start(), x.end(), *role)


def extract(text):
    tapes = ([], [], [])
    for x in find(text):
        tapes[x.role].append(x.symbol)
    return tuple(tuple(s) for s in tapes)


def variants(text):
    yield "translation", text
    color = next((h for h in find(text) if h.role == 1), None)
    if color:
        for key, word in (("substitute", COLORS[(color.symbol+1) % 4]), ("cross_role", "iki")):
            yield key, text[:color.start]+word+text[color.end:]


def grid():
    rng = random.Random(64200)
    for idx in range(12):
        raw = rng.randbytes(8)
        b = c.Book.demo(64201+idx)
        for style in ("prior", "panel"):
            text = t.issue(b, raw, "tiles", "en") if style == "prior" else panel.issue(b, raw, "en")
            yield f"{idx:02d}-{style}", style, b, raw, text


def run(model_path: Path, folder: Path):
    import torch

    from wassermark.encoders import Translator
    from research.rewriting.generate import split

    torch.set_num_threads(1)
    refs = json.loads((Path(__file__).parent/"tr_weights.json").read_text())
    for name, meta in refs["files"].items():
        with (model_path/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"Different file {name}")
    docs = {key: split(text) for key, _, _, _, text in grid()}
    inputs = list(dict.fromkeys(x for doc in docs.values() for x in doc))
    start = time.process_time()
    model = Translator(model_path)
    source = [">>tur<< "+x for x in inputs]
    tokens = model.tokenizer(source)["input_ids"]
    assert all(seq[0] == 39 and len(seq) <= 256 for seq in tokens)
    out = model.translate(source, batch_size=8, max_new_tokens=96, beams=1)
    lookup = dict(zip(inputs, out, strict=True))
    meta = dict(repo=refs["repo"], revision=refs["revision"], target=">>tur<<", sentences=len(source),
                versions={k: version(k) for k in ("torch", "transformers", "sentencepiece")},
                cpu=round(time.process_time()-start, 3), max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    u.dump(folder/"tr.json", dict(meta=meta, outputs={k: " ".join(lookup[s] for s in v) for k,v in docs.items()}))
    print(meta, flush=True)


def summary(folder):
    outputs = json.loads((folder/"tr.json").read_text())["outputs"]
    assert set(outputs) == {key for key, *_ in grid()}
    records = []
    for key, style, b, raw, _ in grid():
        order = b.write(raw)
        statuses, errors = {}, {}
        for step, text in variants(outputs[key]):
            seq = extract(text)
            errors[step] = [u.distance(x, y) for x, y in zip(order, seq)]
            statuses[step] = u.outcome(b, raw, seq)
            if max(errors[step]) <= 1:
                assert statuses[step] == "correct"
        records.append(dict(key=key, style=style, errors=errors, statuses=statuses,
                            joint=len(statuses)==3 and all(ok=="correct" for ok in statuses.values())))
    counts = {}
    for style in ("prior", "panel"):
        data = [x for x in records if x["style"] == style]
        row = dict(n=len(data), exact=sum(not any(x["errors"]["translation"]) for x in data),
                   joint=sum(x["joint"] for x in data),
                   failures_by_role=[sum(x["errors"]["translation"][j] > 1 for x in data) for j in range(3)])
        for step in ("translation", "substitute", "cross_role"):
            row[step] = Counter(x["statuses"].get(step, "no_target") for x in data)
        counts[style] = row
    return dict(counts=counts, rows=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.model is not None:
        run(args.model, args.folder)
    report = summary(args.folder)
    u.dump(args.folder/"scores.json", report)
    print(report["counts"])

