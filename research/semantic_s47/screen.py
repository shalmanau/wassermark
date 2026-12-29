"""S47-A feasibility check. No language model or private keys required."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from math import comb, fsum
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "auto_rewrite" / "external_sources.jsonl"
UD_SHA = "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"
LEADS = frozenset("""
if when whenever while unless although because before after until once since as though even
during by in at on under over with without for through from near around between within
outside across throughout against into despite upon via
""".split())


@dataclass(frozen=True)
class Node:
    index: int
    lemma: str
    ud: str
    head: int
    rel: str


def parse(block: str):
    """UDPipe token indices are local to each sentence. Skip multiword token lines."""
    sent = []
    for line in block.splitlines() + [""]:
        if not line:
            if sent:
                yield sent
                sent = []
            continue
        if line.startswith("#"):
            continue
        c = line.split("\t")
        if c[0].isdigit():
            sent.append(Node(int(c[0]), c[2].casefold(), c[3], int(c[6]), c[7].split(":")[0]))


def eligible(sent):
    root, = (w.index for w in sent if not w.head)
    words = [w for w in sent if w.ud != "PUNCT"]
    heads = [w for w in sent if w.head == root and w.rel in ("advcl", "obl")]
    accepted = []
    for h in heads:
        selected = {h.index}
        while True:
            update = {w.index for w in sent if w.head in selected} - selected
            if not update:
                break
            selected.update(update)
        position = [i for i, w in enumerate(words) if w.index in selected]
        size = len(position)
        if size < 2 or len(words) - size < 3 or size != position[-1] - position[0] + 1:
            continue
        if position[0] and position[-1] != len(words) - 1:
            continue
        lead = words[position[0]].lemma
        if lead in LEADS:
            accepted.append((h.rel, position[0], lead))
    # advcl precedes obl in lexicographic order. Choose one interval deterministically.
    found = min(accepted, default=None)
    return bool(heads), found


def bsc(m: int, alpha: float, error: float) -> float:
    """Mass of the most likely alpha fraction of additive bit errors with tie splitting."""
    if not 0 <= error <= .5:
        raise ValueError("This ordering is for bit error up to 1/2")
    remaining = alpha * 2**m
    parts = []
    for j in range(m + 1):
        take = min(remaining, comb(m, j))
        parts.append(take * (error ** j) * ((1 - error) ** (m - j)))
        remaining -= take
        if remaining <= 0:
            break
    return min(1., fsum(parts))


def bec(m: int, alpha: float, erasure: float) -> float:
    """Assume the reader can identify all erased positions without error."""
    return fsum(comb(m, i) * (1-erasure)**i * erasure**(m-i) * min(1., alpha*2**i)
                for i in range(m+1))


def limited(m: int, alpha: float, radius: int) -> float:
    return min(1., alpha * sum(comb(m, i) for i in range(min(m, radius)+1)))


def summary(ms: list[int], alpha: float) -> dict:
    return {
        "n": len(ms),
        "histogram": {str(k): v for k, v in sorted(Counter(ms).items())},
        "mean_m": mean(ms),
        "unrandomized_clean_screen": sum(1 <= alpha * 2**m for m in ms),
        "clean_ceiling": mean(bsc(m, alpha, 0) for m in ms),
        "clean_at_most_1_changed_ceiling": mean(limited(m, alpha, 1) for m in ms),
        "clean_at_most_3_changed_ceiling": mean(limited(m, alpha, 3) for m in ms),
        "model_bit_flip_10pct": mean(bsc(m, alpha, .10) for m in ms),
        "model_erasure_25pct": mean(bec(m, alpha, .25) for m in ms),
    }


def run(model_dir):
    from ufal.udpipe import Pipeline, Model, ProcessingError

    model = model_dir / "english-ewt.udpipe"
    if hashlib.sha256(model.read_bytes()).hexdigest() != UD_SHA:
        raise ValueError("Use the EWT model in S30-R")
    weights = Model.load(str(model))
    if weights is None:
        raise ValueError("Cannot load English UDPipe model")
    pipe = Pipeline(weights, "tokenize", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
    rows = []
    for line in SOURCES.read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        err = ProcessingError()
        ud = pipe.process(task["text"], err)
        if err.occurred():
            raise ValueError(err.message)
        sentences = [eligible(s) for s in parse(ud)]
        choices = [{"sentence": i, "relation": f[0], "front": f[1] == 0, "lead": f[2]}
                   for i, (_, f) in enumerate(sentences) if f is not None]
        rows.append(dict(id=task["id"], question=task["index"], model=task["model"],
                         sentences=len(sentences), primary=len(choices),
                         broad=sum(a for a, _ in sentences),
                         advcl=sum(c["relation"]=="advcl" for c in choices), choices=choices))
    assert len(rows) == 24 and len({r["id"] for r in rows}) == 24
    by = {}
    for model_name in sorted({r["model"] for r in rows}):
        rr = [r for r in rows if r["model"] == model_name]
        assert len(rr) == 12 and len({r["question"] for r in rr}) == 12
        by[model_name] = {profile: {str(a): summary([r[profile] for r in rr], a) for a in (.01, .001)}
                          for profile in ("primary", "advcl", "broad")}
    return dict(parser_sha256=UD_SHA, source_sha256=hashlib.sha256(SOURCES.read_bytes()).hexdigest(),
                rows=rows, summary=by)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_dir", type=Path)
    cli.add_argument("--out", type=Path, default=HERE / "screen.json")
    args = cli.parse_args()
    args.out.write_text(json.dumps(run(args.model_dir), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
