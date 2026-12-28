"""Verify Q2 replay and diagnose the pretrained H2c-3 switch threshold offline."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.greedy import (
    DELTA, END, FROZEN, MAX_GAP, MODELS, PAD, ROOT, TOP_K, digest, first_switch, lexical_data,
)
from research.diffusion.qwen_engineering import BYTE_ALPHABET

KINDS = ("ar", "boundary", "confident", "fallback")


def read(path):
    return json.loads(path.read_text())


def segmentations(text, count, vocab, width):
    """Number of possible BPE paths of given length, capped at 2."""
    if "\ufffd" in text:
        return None
    raw = "".join(BYTE_ALPHABET[b] for b in text.encode("utf-8"))
    n = len(raw)
    ends = [[j for j in range(i+1, min(n, i+width)+1) if raw[i:j] in vocab]
            for i in range(n)]+[[]]
    ways = {0: 1}
    for t in range(count):
        remaining = count-t-1
        updated = Counter()
        for i, num in ways.items():
            for j in ends[i]:
                if remaining <= n-j <= remaining*width:
                    updated[j] = min(2, num+updated[j])
        ways = updated
    return int(ways.get(n, 0))


def compare(original, output, tok, vocab, width, calls):
    if original["source"] != output["source"]:
        raise ValueError("Reordered Q2 prompts")
    text = original["completion"]
    if tok.decode(output["ids"], skip_special_tokens=False) != output["completion"]:
        raise ValueError("Cannot decode replay")
    n = segmentations(text, original["n_tokens"], vocab, width)
    if n == 0:
        raise ValueError("Impossible original token count")
    equal = text == output["completion"] and original["n_tokens"] == len(output["ids"])
    return dict(text=text == output["completion"], length=original["n_tokens"] == len(output["ids"]),
                calls=calls == original["forward_calls_batch"],
                equals_retokenized=output["ids"] == tok.encode(text, add_special_tokens=False).ids,
                unique_ids=equal and n == 1, ambiguous_ids=n == 2, invalid_utf8=n is None)


def events(data, family, outputs, calls, weights, classes):
    top = data["ids"]
    logits = data["logits"].astype(np.float64)
    if (top.shape != (len(data["row"]), TOP_K) or logits.shape != top.shape
            or not np.isfinite(logits).all() or np.any(np.diff(logits, axis=-1) > 0)
            or not np.array_equal(top[:, 0], data["native"]) or top.min() < 0
            or np.any(np.diff(np.sort(top, axis=-1), axis=-1) == 0)):
        raise ValueError("Corrupt top-64")
    if (data["step"].min() < 1 or data["step"].max() > calls
            or np.any(np.diff(data["step"]) < 0)):
        raise ValueError("Invalid call index")
    prob, entropy = data["p_max"], data["entropy"]
    gap = logits[:, :1]-logits
    if (not np.isfinite(prob).all() or not np.isfinite(entropy).all() or np.min(prob) <= 0
            or np.max(prob*np.exp(-gap).sum(-1)) > 1+1e-8
            or np.any(entropy < -np.log(prob)-1e-8)):
        raise ValueError("Invalid probability or entropy")
    pad = max(0, int(top.max())-len(weights)+1)
    w, cl = np.pad(weights, (0, pad)), np.pad(classes, (0, pad), constant_values=-1)
    used = [dict() for _ in outputs]
    rows = [[] for _ in outputs]
    kinds = {}
    for i, row in enumerate(data["row"]):
        step, pos, native, kind = (int(data[name][i]) for name in ("step", "position", "native", "kind"))
        if not (0 <= row < len(outputs)) or pos < 0 or pos in used[row]:
            raise ValueError("Invalid or duplicate token commitment")
        if not (0 <= kind < len(KINDS)) or (kind == 0) != (family == "ar"):
            raise ValueError("Unexpected decoder action")
        if (kind == 2 and prob[i] < .9-1e-6) or (kind == 3 and prob[i] > .9+1e-6):
            raise ValueError("Confidence action inconsistent with raw logits")
        used[row][pos] = native
        kinds.setdefault((row, step), []).append(kind)
        ids = outputs[row]["ids"]
        status = "visible" if pos < len(ids) else ("stop" if pos == len(ids) and pos < 48 else "tail")
        choice = first_switch(gap[i], w[top[i]], cl[top[i]])
        if choice["switch"] and kind == 2:
            raise AssertionError("Changed a confident commitment")
        if choice["switch"] != (choice["tau"] is not None and choice["tau"] < DELTA):
            raise AssertionError("Switch certificate and logit comparison disagree")
        rows[row].append(dict(step=step, status=status, kind=KINDS[kind], top=float(prob[i]),
                              entropy=float(entropy[i]), margin=float(gap[i, 1]),
                              close=bool(gap[i, 1] <= MAX_GAP), **choice))
    for key, group in kinds.items():
        if len(group) > 1 and set(group) != {2}:
            raise ValueError(f"Only high-confidence commitments can be parallel at {key}")
    for row, output in enumerate(outputs):
        ids = output["ids"]
        if any(used[row].get(j) != token for j, token in enumerate(ids)):
            raise ValueError("Visible output does not replay")
        if len(ids) < 48 and used[row].get(len(ids)) not in (PAD, END):
            raise ValueError("Missing or unexpected stop token")
    return rows


def stats(items):
    if not items:
        return {"n": 0}
    basic = dict(n=len(items), kinds=dict(Counter(x["kind"] for x in items)),
                 close=sum(x["close"] for x in items),
                 lexical_competitor=sum(x["competitors"] > 0 for x in items),
                 any_delta=sum(x["any_delta"] for x in items), switches=sum(x["switch"] for x in items))
    for name in ("top", "entropy", "margin"):
        vals = [x[name] for x in items]
        basic[name] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)))
    return basic


def opportunities(rows):
    result = []
    for events_for_row in rows:
        switches = [x for x in events_for_row if x["switch"]]
        result.append(dict(
            close=any(x["close"] for x in events_for_row),
            lexical_competitor=any(x["competitors"] for x in events_for_row),
            any_delta=any(x["any_delta"] for x in events_for_row),
            switch=bool(switches), visible_first=bool(switches and switches[0]["status"] == "visible"),
        ))
    return dict(n=len(rows), **{name: sum(x[name] for x in result) for name in result[0]})


def family_report(args, info, family, model, table, diagnostic, ledger):
    token_file = args.models/model/"tokenizer.json"
    expected = read(ROOT/"src/wassermark/qwen25.json")[model]
    if (digest(token_file) != expected["files"]["tokenizer.json"]
            or info["revision"] != expected["revision"]):
        raise ValueError("Different checkpoint")
    tok = Tokenizer.from_file(str(token_file))
    vocab = {tok.id_to_token(i) for i in range(PAD)}
    width = max(map(len, vocab))
    _, weights, classes = lexical_data(tok, table)
    old = args.q2/(family+".jsonl")
    if digest(old) != diagnostic["families"][family]["sha256"]:
        raise ValueError("Use original Q2 tuning records")
    original = [json.loads(s) for s in old.read_text().splitlines()]
    rows, audit = [], []
    if [batch["offset"] for batch in info["batches"]] != list(range(0, 24, 4)):
        raise ValueError("Incomplete Q2 replay")
    for batch in info["batches"]:
        i = batch["offset"]
        path = args.trace/f"{family}-{i:02d}.npz"
        outputs = read(path.with_suffix(".json"))
        ledger[path.name] = digest(path)
        ledger[path.with_suffix(".json").name] = digest(path.with_suffix(".json"))
        for old_row, new in zip(original[i:i+4], outputs, strict=True):
            audit.append(compare(old_row, new, tok, vocab, width, batch["calls"]))
        with np.load(path, allow_pickle=False) as data:
            saved = dict(data)
        if len(saved["row"]) != batch["commitments"]:
            raise ValueError("Truncated replay")
        rows.extend(events(saved, family, outputs, batch["calls"], weights, classes))
    check = {k: sum(x[k] for x in audit) for k in audit[0]}
    match = all(check[k] == 24 for k in ("text", "length", "calls"))
    all_positions = [x for row in rows for x in row]
    positions = dict(all=stats(all_positions))
    for status in ("visible", "stop", "tail"):
        positions[status] = stats([x for x in all_positions if x["status"] == status])
    by_kind = {kind: stats([x for x in all_positions if x["kind"] == kind]) for kind in KINDS}
    total = opportunities(rows)
    groups = [opportunities(rows[i:i+12]) for i in (0, 12)]
    passed = (match and total["switch"] >= 6 and total["visible_first"] >= 4
              and all(g["switch"] >= 2 for g in groups))
    return dict(audit=check, matched=match, positions=positions, by_kind=by_kind,
                sources=total, groups=groups, gate=passed,
                seconds=sum(b["seconds"] for b in info["batches"]),
                calls=sum(b["calls"] for b in info["batches"]))


def run(args):
    diagnostic = read(Path(__file__).with_name("greedy.json"))
    meta = read(args.trace/"stats.json")
    if (meta["tune_sha256"] != diagnostic["tune_sha256"] or meta["cpu_threads"] != 2
            or meta["batch"] != 4 or meta["max_new_tokens"] != 48 or meta["top_k"] != TOP_K
            or meta["dtype"] != "float32" or digest(args.tables) != FROZEN):
        raise ValueError("Unexpected trace or H2 weights")
    with np.load(args.tables, allow_pickle=False) as f:
        table = {k: f[k] for k in ("en", "a1_17")}
    ledger = {"stats.json": digest(args.trace/"stats.json")}
    families = {k: family_report(args, meta["families"][k], k, name, table, diagnostic, ledger)
                for k, name in MODELS.items()}
    return dict(inputs_sha256=ledger, environment={k: v for k, v in meta.items() if k != "families"},
                families=families, gate=all(v["gate"] for v in families.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "models", "tables", "q2", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new report name")
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, info in result["families"].items():
        print(name, info["audit"], info["sources"], info["gate"])
