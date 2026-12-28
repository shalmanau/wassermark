"""H2c-3. Inspect already published Q2 checks. This file runs no model."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import digest, source_lexicon

ROOT = Path(__file__).resolve().parents[2]
PAD, START, END, MASK = 151643, 151644, 151645, 151665
TOP_K, MAX_GAP, DELTA = 64, math.log(2.0), 0.5
FROZEN = "1ff9c4bb8860afa1dff42809598111afd46209945f601a20bfef0d3663ea83e9"
MODELS = {"ar": "Qwen2.5-1.5B-Instruct", "fast": "Fast_dLLM_v2_1.5B"}


def lexical_data(tok, table, column="a1_17"):
    """Keep distinct leading-space and initial-case classes for replacements."""
    names = source_lexicon(tok)[:PAD] + [None] * 3
    by_name = dict(zip(table["en"], table[column], strict=True))
    weights = np.array([by_name.get(w, 0.) for w in names], dtype=np.float64)
    classes = np.full(PAD + 3, -1, dtype=np.int8)
    for i in np.flatnonzero(weights):
        token = tok.id_to_token(int(i))
        classes[i] = 2 * token.startswith("Ġ") + token.removeprefix("Ġ")[0].isupper()
    return names, weights, classes


def first_switch(gaps, weights, classes):
    """Row 0 is the deterministic winner. Return infinity for no finite switch."""
    if not (len(gaps) == len(weights) == len(classes)) or not len(gaps):
        raise ValueError("Incompatible rows")
    if gaps[0] != 0 or np.min(gaps) < 0:
        raise ValueError("The first candidate must be a maximizer")
    gain = weights - weights[0]
    allowed = ((classes == classes[0]) & (classes >= 0) & (gaps <= MAX_GAP)
               & (weights != 0) & (weights[0] != 0))
    possible = allowed & (gain > 0)
    tau = float(np.min(gaps[possible] / gain[possible], initial=np.inf))
    surplus = np.where(possible, DELTA * gain - gaps, -np.inf)
    row = int(surplus.argmax()) if float(surplus.max()) > 0 else 0
    return dict(competitors=max(0, int(allowed.sum())-1),
                tau=tau if np.isfinite(tau) else None,
                any_delta=bool(np.isfinite(tau)), switch=bool(row),
                regret=float(gaps[row]), gain=float(gain[row]))


def reference_row(raw, weights, classes, column):
    logits = raw[:END+1].astype(np.float64, copy=True)
    logits[START] = -np.inf
    ids = np.argsort(-logits, kind="stable")[:TOP_K]
    mass = np.exp(logits-logits[ids[0]])
    p = mass/mass.sum()
    gaps = logits[ids[0]]-logits[ids]
    switch = first_switch(gaps, weights[ids], classes[ids])
    if p.max() > 2/3 and switch["competitors"]:
        raise AssertionError("Invalid probability-gap relation")
    return dict(column=int(column), target=int(column)+1, committed_here=bool(column == 38),
                top_id=int(ids[0]), p_top=float(p.max()), margin=float(gaps[1]),
                entropy_nats=float(-np.dot(p[p > 0], np.log(p[p > 0]))),
                close_rivals=int((gaps <= MAX_GAP).sum())-1,
                active_top=bool(weights[ids[0]] != 0), **switch)


def reference(path, weights, classes):
    with np.load(path, allow_pickle=False) as data:
        if (int(data["prefix"]) != 39 or data["cols"].tolist() != [31, 38, 39, 43]
                or data["input"].shape != (1, 64) or not np.all(data["input"][0, 39:] == MASK)
                or str(data["dtype"]) != "float32"):
            raise ValueError("Expected the published ice example")
        def summarize(key):
            return [reference_row(raw, weights, classes, col)
                    for raw, col in zip(data[key][0], data["cols"], strict=True)]
        direct, cached = summarize("scores"), summarize("cached")
    same = all(all(a[k] == b[k] for k in ("top_id", "switch", "any_delta", "competitors"))
               for a, b in zip(direct, cached, strict=True))
    return dict(sha256=digest(path), direct=direct, cached=cached, same_decisions=same)


def snapshot(path, tune, tok, names, weights):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len(rows) != 24 or any(r["source"] != t["source"] or r["prompt"] != t["prompt"]
                              for r, t in zip(rows, tune, strict=True)):
        raise ValueError("Only Q2 tune[:24] in original order is permitted")
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids
    def bag(values):
        return Counter(names[i] for i in values if i < PAD and weights[i])
    total, lexical, active, copied, supplied, score = [], [], [], [], [], []
    for r in rows:
        output = ids(r["completion"])
        if any(i >= PAD for i in output):
            raise ValueError("Control ID in retokenized output")
        found = bag(output)
        total.append(len(output))
        supplied.append(r["n_tokens"])
        lexical.append(sum(names[i] is not None for i in output))
        active.append(found.total())
        copied.append((found & bag(ids(r["prompt"]))).total())
        score.append(float(weights[output].sum()/math.sqrt(max(1, lexical[-1]))))
    return dict(sha256=digest(path), sources=len(rows), native=sum(supplied),
                retokenized=sum(total), changed_length=int(np.sum(np.not_equal(total, supplied))),
                lexical=sum(lexical), active=sum(active), active_copied=sum(copied),
                active_median=float(np.median(active)), active_answers=int(np.count_nonzero(active)),
                score_mean=float(np.mean(score)), score_sd=float(np.std(score, ddof=1)),
                groups=[dict(n_answers=12, tokens=sum(total[i:i+12]), active=sum(active[i:i+12]))
                        for i in (0, 12)])


def run(args):
    info = json.loads((ROOT / "src/wassermark/qwen25.json").read_text())
    sources = json.loads((ROOT / "research/qwen/sources.json").read_text())
    if digest(args.tune) != sources["files"]["tune"]["sha256"] or digest(args.tables) != FROZEN:
        raise ValueError("Expected pinned Q2 tuning data and original H2a tables")
    tune = [json.loads(line) for line in args.tune.read_text().splitlines()[:24]]
    with np.load(args.tables, allow_pickle=False) as f:
        tables = {name: f[name] for name in ("en", "a1_17")}
    vocab, families = None, {}
    for family, model in MODELS.items():
        path = args.models/model/"tokenizer.json"
        if digest(path) != info[model]["files"]["tokenizer.json"]:
            raise ValueError("Wrong tokenizer")
        tok = Tokenizer.from_file(str(path))
        current = [tok.id_to_token(i) for i in range(PAD)]
        if vocab is None:
            vocab = current
        if vocab != current or not all(vocab):
            raise ValueError("Ordinary token IDs differ")
        names, weights, classes = lexical_data(tok, tables)
        families[family] = snapshot(args.q2/(family+".jsonl"), tune, tok, names, weights)
        if family == "fast":
            ref = reference(args.reference, weights, classes)
    return dict(ordinary_ids=len(vocab), active_ids=int(np.count_nonzero(weights)),
                key=17, delta=DELTA, gap=MAX_GAP, top_k=TOP_K,
                tables_sha256=FROZEN, tune_sha256=digest(args.tune), families=families, reference=ref,
                gate=bool(ref["same_decisions"] and all(x["active_answers"] >= 18 for x in families.values())),
                short_warning=bool(any(x["active_median"] < 6 for x in families.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "tables", "tune", "q2", "reference", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new path for the replication")
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["gate"], result["short_warning"])
