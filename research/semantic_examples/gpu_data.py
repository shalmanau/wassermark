"""Generate paired S13 writing prompts, separating generation input from the answer key."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .render import labels
from .worlds import DOMAINS, N, PUBLIC, book

PROMPTS = (
    ("How does a train's speed tell us how far it travels, and when would this shortcut be misleading?",
     "On a straight stretch of track, a train cruises steadily at {a} for {b} and covers {c}."),
    ("How could you predict how much water a pump will add to a tank without watching a gauge?",
     "A pump delivers {a} for {b}, adding {c} of water to a large tank with no outflow."),
    ("Why is the power rating of an electrical device different from the energy it uses?",
     "A device draws a constant {a} for {b}, using {c} of energy."),
    ("Why do we multiply the dimensions of a rectangular plot to find its area instead of adding them?",
     "A flat rectangular plot measures {a} along the short side and {b} along the long side. Its area is {c}."),
    ("How can an event organizer estimate gross ticket revenue, and why is it different from profit?",
     "Each admission costs {a}. The box office sells {b} with no discounts or extra fees. Gross revenue is {c}."),
    ("Why can a baker scale the amount of flour in a recipe by the number of loaves?",
     "Each loaf requires {a} of flour. A batch of {b} of the same size uses {c} of flour."),
)
SYSTEM = (
    "You are a clear and accurate tutor writing for a curious middle school student. "
    "Answer in one natural English paragraph of about 70 to 95 words. "
    "Use ordinary prose without headings, lists, displayed calculations or formulas."
)


def make() -> tuple[list[dict], list[dict]]:
    # Independent random streams keep the unmarked examples independent of the books.
    plain = np.random.Generator(np.random.PCG64(1561372))
    selected = np.random.Generator(np.random.PCG64(1561373))
    rows, truth = [], []
    for d, (question, note) in enumerate(PROMPTS):
        source = f"s13-{d:02d}"
        key = PUBLIC[d % len(PUBLIC)]
        entries = book(key)[d]
        for arm, index in (("plain", int(plain.integers(N))),
                           ("marked", int(selected.choice(entries)))):
            a, b, c = labels(d, index, "digits")
            prompt = (question + "\n\nIllustrate the reasoning with this hypothetical example. "
                      "Work all three quantities and their units into your explanation. "
                      + note.format(a=a, b=b, c=c))
            rows.append(dict(source=source, prompt=prompt, system=SYSTEM, seed=1651301 + d, arm=arm))
            truth.append(dict(source=source, arm=arm, question=question, domain=DOMAINS[d].name,
                              index=index, key_seed=key, values=DOMAINS[d].values(index)))
    return rows, truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if not json.loads((folder / "pilot_results.json").read_text())["gpu_gate"]:
        raise RuntimeError("mechanism check failed")
    rows, truth = make()
    writing = folder / "pilot.jsonl"
    labels_path = folder / "pilot_truth.json"
    writing.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    labels_path.write_text(json.dumps(truth, indent=2) + "\n")
    for path in [writing, labels_path]:
        print(path, sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
