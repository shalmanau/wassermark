"""Verify a complete H2b run, fixed-key C4 web FPR and calibration sensitivity.

All thresholds and decisions in the original report remain unchanged.
No generation, translation or prompting takes place here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from experiments.cards import repeat3
from research.diffusion.align import SEEDS, digest
from research.diffusion.controls import Mark, METHODS, delete_words
from research.diffusion.pilot import DATA, TOKENIZER_SHA
from research.diffusion.report import _pools, VIEWS, ALPHAS
from wassermark.evaluation import assert_disjoint_sources, empirical_threshold, rate


def paired_bootstrap(delta, calibration, paired_ids, calibration_ids, *, draws=3000):
    """Axes are method, key and source. Redraw only the source axis in each pool."""
    i, j = len(paired_ids), len(calibration_ids)
    if len(set(paired_ids)) != i or len(set(calibration_ids)) != j:
        raise ValueError("Duplicated source ID")
    assert_disjoint_sources(paired=paired_ids, calibration=calibration_ids)
    if (delta.shape != (len(METHODS), len(SEEDS), i)
            or calibration.shape != (len(METHODS), len(SEEDS), j) or METHODS[-1] != "h2"):
        raise ValueError("Wrong method, key or source counts")
    delta = delta[..., np.argsort(paired_ids)]
    calibration = calibration[..., np.argsort(calibration_ids)]
    sd = calibration.std(axis=-1, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("Constant calibration scores")
    d = (delta.mean(axis=-1)/sd).mean(axis=1)
    effects = d[-1]-d[:-1]
    paired_rng = np.random.default_rng(715)
    calibration_rng = np.random.default_rng(716)
    trial = np.full((draws, len(METHODS)), np.nan)
    for k in range(0, draws, 64):
        count = min(draws-k, 64)
        p = paired_rng.integers(0, i, size=(count, i))
        c = calibration_rng.integers(0, j, size=(count, j))
        boot_sd = calibration[..., c].std(axis=-1, ddof=1)
        numerator = delta[..., p].mean(axis=-1)
        standardized = np.divide(numerator, boot_sd, where=boot_sd > 0,
                                 out=np.full_like(numerator, np.nan))
        trial[k:k+count] = standardized.mean(axis=1).T
    valid = np.isfinite(trial).all(axis=1)
    if not valid.any():
        raise ValueError("No bootstrap resample with nonzero calibration deviations")
    trial = trial[valid]
    diffs = trial[:, -1:] - trial[:, :-1]
    worst = diffs.min(axis=1)
    winners = diffs == worst[:, None]
    frequency = (winners/winners.sum(axis=1, keepdims=True)).mean(axis=0)
    radius = float(np.quantile(np.abs(diffs-effects).max(axis=1), .95))
    minimum = float(effects.min())
    return dict(n_paired=i, n_calibration=j, draws=draws, paired_seed=715, calibration_seed=716,
                skipped=int((~valid).sum()), intervals_usable=bool(valid.mean() >= .95),
                d=dict(zip(METHODS, d.tolist(), strict=True)),
                strongest_control_frequency=dict(zip(METHODS[:-1], frequency.tolist(), strict=True)),
                h2_minus_best=minimum, reselected_ci95=np.quantile(worst, [.025, .975]).tolist(),
                simultaneous_radius95=radius, simultaneous_ci95=[minimum-radius, minimum+radius])


def assembly(rows, sources, tok):
    expected = {"calibration": 1152, "negative": 1152, "paired": 288, "tune": 48}
    if set(expected) != set(sources) or len(rows) != 6048:
        raise ValueError("Expected complete H2b, no excluded rows")
    prompts = {}
    for group, n in expected.items():
        prompts[group] = {r["source"]: r["prompt_ids"] for r in sources[group]}
        if len(prompts[group]) != n or len(sources[group]) != n:
            raise ValueError("Wrong source count")
    assert_disjoint_sources(**{k: list(v) for k, v in prompts.items()})
    arms = {(k, "clean", 0) for k in ("calibration", "negative", "paired")}
    arms.update(("paired", method, key) for method in METHODS for key in SEEDS)
    received = {a: [] for a in arms}
    summary = {"-".join(map(str, a)): Counter() for a in sorted(arms)}
    for row in rows:
        arm = (row["group"], row["method"], row["key"])
        if arm not in arms or prompts[arm[0]].get(row["source"]) != row["prompt_ids"]:
            raise ValueError("Unknown group or prompt mismatch")
        received[arm].append(row["source"])
        ids = row["ids"]
        if (len(ids) != 32 or min(ids) < 0 or max(ids) >= 50256 or tok.decode(ids) != row["en"]
                or not math.isclose(repeat3(ids), row["repeat3"], abs_tol=1e-12)
                or (tok.encode(row["en"]).ids != ids) != row["retokenized_changed"]
                or delete_words(row["en"], row["source"]) != row["cut"]):
            raise ValueError("Token, repetition or postprocessing mismatch")
        if not all(math.isfinite(row[key]) for key in ("kl", "base_nll", "external_nll")):
            raise ValueError("Missing or non-finite quality metrics")
        ctr = summary["-".join(map(str, arm))]
        ctr["n"] += 1
        ctr["retokenized_changed"] += int(row["retokenized_changed"])
        ctr["nonzero_repetition"] += int(row["repeat3"] > 0)
        for view in VIEWS:
            ctr[f"blank_{view}"] += int(not row[view].strip())
            ctr[f"replacement_char_{view}"] += int("\ufffd" in row[view])
        ctr["blank_en_nonblank_de"] += int(not row["en"].strip() and bool(row["de"].strip()))
    if any(v != list(prompts[a[0]]) for a, v in received.items()):
        raise ValueError("Missing, repeated or reordered examples")
    return summary


def web_fragments(path, source_ids, tok):
    if digest(path) != DATA["processed_c4.json"][1]:
        raise ValueError("Wrong C4 version")
    targets = set(source_ids)
    texts = {}
    short = 0
    with path.open() as stream:
        for i, line in enumerate(stream):
            if i in targets:
                seq = tok.encode(json.loads(line)["natural_text"]).ids[:32]
                short += int(len(seq) < 32)
                texts[i] = tok.decode(seq)
    if set(texts) != targets or len(targets) != len(source_ids):
        raise ValueError("Missing or duplicate web sources")
    return [texts[i] for i in source_ids], dict(n=len(texts), short=short,
                blank=sum(not t.strip() for t in texts.values()),
                replacement_char=sum("\ufffd" in t for t in texts.values()))


def score_groups(mark, pools):
    sizes = [len(v) for v in pools.values()]
    all_rows = [r for seq in pools.values() for r in seq]
    scores, blanks = {}, {}
    for view in VIEWS:
        z, _ = mark.score([r[view] for r in all_rows], "de" if view == "de" else "en")
        if not np.isfinite(z).all():
            raise ValueError("Non-finite score")
        scores[view] = dict(zip(pools, np.split(z, np.cumsum(sizes)[:-1]), strict=True))
        blanks[view] = {label: np.array([not r["en"].strip() or not r[view].strip() for r in seq])
                        for label, seq in pools.items()}
    return scores, blanks


def audit_point(item, scores, blanks):
    view, origin = item["view"], item["threshold_from"]
    threshold = item["threshold_strict_gt"]
    computed = empirical_threshold(scores[origin]["calibration"], item["nominal_fpr"])
    if not math.isclose(threshold, computed, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Published threshold did not reproduce")
    change = {}
    for name, pool in (("tpr", "marked"), ("fpr", "negative")):
        positive = scores[view][pool] > threshold
        old = item[name]
        if int(positive.sum()) != old["k"] or len(positive) != old["n"]:
            raise ValueError("Published numerator did not reproduce")
        k = int((positive & ~blanks[view][pool]).sum())
        if k != old["k"]:
            change[name] = dict(previous=old["k"], abstaining=k, n=old["n"])
    return change


def read(path):
    return json.loads(path.read_text())


def run(args):
    base = args.run
    report, meta, sources = (read(base/(n+".json")) for n in ("report", "progress", "sources"))
    tables = args.tables or (base/"tables.npz")
    if (digest(tables) != meta["fit"]["table_sha256"] or digest(args.tokenizer) != TOKENIZER_SHA
            or digest(base/"sources.json") != meta["source_sha256"]
            or meta["smoke"] or meta["seed_keys"] != list(SEEDS)):
        raise ValueError("Input validation failed")
    tok = Tokenizer.from_file(str(args.tokenizer))
    # U+0085, U+2028 and U+2029 may be literal characters inside a JSON string.
    # Only a newline between records is a separator here.
    with (base/"transformed.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(s) for s in f]
    quality = assembly(rows, sources, tok)
    ids = {name: [r["source"] for r in group] for name, group in sources.items()}
    texts, web = web_fragments(args.c4, ids["negative"], tok)
    web["by_key"] = {}
    with np.load(tables, allow_pickle=False) as data:
        weights = dict(data)
    changed = []
    seen = set()
    delta = np.empty((len(METHODS), len(SEEDS), 288))
    cal = np.empty((len(METHODS), len(SEEDS), 1152))
    for i, method in enumerate(METHODS):
        for j, key in enumerate(SEEDS):
            mark = Mark(method, key, weights, tok)
            pools = _pools(rows, method, key)
            scores, blanks = score_groups(mark, pools)
            delta[i, j] = scores["de"]["marked"]-scores["de"]["clean"]
            cal[i, j] = scores["de"]["calibration"]
            web_z, empty = mark.score(texts, "en")
            tag = f"{method}-{key}"
            web["by_key"][tag] = dict(zero_features=int(empty), points=[])
            for item in report["points"]:
                if item["method"] != method or item["key"] != key:
                    continue
                view, origin, alpha = item["view"], item["threshold_from"], item["nominal_fpr"]
                cell = (tag, view, origin, alpha)
                if cell in seen:
                    raise ValueError("Repeated report cell")
                seen.add(cell)
                difference = audit_point(item, scores, blanks)
                if difference:
                    changed.append(dict(method=method, key=key, view=view, threshold_from=origin,
                                        nominal=alpha, counts=difference))
                if view == origin == "en":
                    fpr = rate(int(np.sum(web_z > item["threshold_strict_gt"])), len(web_z))
                    web["by_key"][tag]["points"].append(dict(
                        nominal=alpha, threshold=item["threshold_strict_gt"], web_fpr=fpr,
                        generated_negative_hits=item["fpr"]["k"],
                        difference=fpr["estimate"]-item["fpr"]["estimate"],
                        lower_above_nominal=fpr["lo"] > alpha))
            del mark
    expected = {(f"{method}-{key}", view, origin, alpha)
                for method in METHODS for key in SEEDS for view in VIEWS
                for origin in {view, "en"} for alpha in ALPHAS}
    if seen != expected or len(report["points"]) != len(expected):
        raise ValueError("Incomplete report")
    uncertainty = paired_bootstrap(delta, cal, ids["paired"], ids["calibration"])
    primary = report["summary"]["check"]["difference"]
    if not math.isclose(uncertainty["h2_minus_best"], primary["delta"], abs_tol=1e-10):
        raise ValueError("Primary effect mismatch")
    uncertainty["fixed_ci95"] = [primary["lo"], primary["hi"]]
    files = [args.c4, args.tokenizer, tables, base/"report.json", base/"sources.json",
             base/"progress.json", base/"transformed.jsonl"]
    return dict(model=meta["model"], device=meta["device"], inputs_sha256={f.name: digest(f) for f in files},
                groups=quality, verified_cells=len(seen), changed_after_abstention=changed,
                web=web, de_calibration=uncertainty)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tokenizer", "c4", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--tables", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new report path")
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["model"], result["verified_cells"], result["de_calibration"])
