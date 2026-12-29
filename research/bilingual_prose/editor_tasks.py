"""Pack S20c tasks without labels. The sender reads A and B only."""
from pathlib import Path
import argparse
import json

import numpy as np

from research.rewriter4.tasks import pack
from .optimize import dual, one
from .pilot import Project, render
from .prepare import sha

HERE = Path(__file__).parent
KEYS = list(range(625001, 625013))
TOPICS = ("birds", "noise")
ARMS = ("dual", "A", "half", "plain")
PROMPTS = {
    "birds": {
        "translate": (
            "Переведи текст на естественный английский язык для школьников. "
            "Сохрани смысл и подробности. Верни только перевод.", 768),
        "paraphrase": (
            "Перескажи текст на естественном русском языке для другого школьного учебника. "
            "Измени формулировки и строение предложений, сохрани смысл и подробности. "
            "Верни только новый текст.", 1024),
    },
    "noise": {
        "translate": (
            "Translate the text into natural Russian for school students. "
            "Preserve the meaning and details. Return only the translation.", 1024),
        "paraphrase": (
            "Rewrite the text in natural English for a different school textbook. "
            "Use different wording and sentence structures, keeping the meaning and details. "
            "Return only the new text.", 768),
    },
}


def cases(cache: Path, topic: str):
    manifest = json.loads((cache / f"{topic}-manifest.json").read_bytes())
    ab = cache / f"{topic}-B.json"
    if sha(ab) != manifest["B"]["data_digest"]:
        raise ValueError(f"{topic} incomplete translator data")
    data = json.loads(ab.read_bytes())
    if set(data) != {"A", "B"}:
        raise ValueError("Unexpected translation stage")
    project = Project(cache, "hard", topic)
    project.seeds = KEYS
    a, b = [project.table(data[k]) for k in ("A", "B")]
    options = {
        "dual": dual(a, b).choices,
        "A": one(a),
        "half": one([x + y for x, y in zip(a, b, strict=True)]),
    }
    for arm, choices in options.items():
        for i, seed in enumerate(KEYS):
            yield arm, seed, render(data["A"], choices[:, i])
    yield "plain", None, render(data["A"], np.zeros(len(a), dtype=int))


def labels():
    """Rebuild the assignment from public indices, without the phrase lattice."""
    specs = []
    for topic in TOPICS:
        for arm in ARMS:
            for seed in KEYS if arm != "plain" else [None]:
                for edit in PROMPTS[topic]:
                    specs.append((topic, arm, seed, edit))
    permutation = np.random.default_rng(625101).permutation(len(specs))
    return [specs[i] for i in permutation]


def make(cache: Path):
    texts = {(topic, arm, seed): string for topic in TOPICS
             for arm, seed, string in cases(cache, topic)}
    assert len(texts) == 74
    rows = []
    for i, (topic, arm, seed, edit) in enumerate(labels()):
        instruction, limit = PROMPTS[topic][edit]
        rows.append(dict(id=i, input=texts[topic, arm, seed],
                         instruction=instruction, limit=limit))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    rows = make(args.cache)
    from research.rewriter4.gpu import prepare, tokenizer_from
    batches = prepare(rows, tokenizer_from(args.tokenizer))
    print("texts", len({r["input"] for r in rows}), "rows", len(rows),
          "batches", len(batches), "max input", max(b[-1][1] for b in batches))
    print(pack(rows, folder=HERE, out="bilingual-edits"))
