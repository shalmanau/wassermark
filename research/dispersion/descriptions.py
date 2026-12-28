"""H4.2d. Fix all headline choices, then receive the corresponding AG News leads."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from research.dispersion.news_eval import TOPICS, scores, statistic_id, transform
from research.dispersion.pilot import ALPHAS, SEEDS, choices, gather
from research.methods.news import embed, select
from wassermark.dispersion import key_for
from wassermark.evaluation import empirical_threshold, paired_delta, rank_auc, rate

METHODS = (
    "dispersion", "anchor_mean", "raw_energy", "semfield", "semfield_pl",
    "field_joint", "trait_pos",
)
CONDITIONS = ("title", "description", "description_delete_2")


def words(text):
    return " ".join(re.findall(r"[^_\W]+", unicodedata.normalize("NFKC", text).casefold()))


def repeats(title, description):
    """Whole contiguous token sequence. Punctuation and case are ignored."""
    return bool(title) and " " + title + " " in " " + description + " "


def inspect(source):
    all_test = [r for g in source for r in g[12000:]]
    calibration = [r for g in source for r in g[:12000]]
    ids = [r[0] for r in all_test + calibration]
    if len(set(ids)) != 39360 or len(ids) != 39360:
        raise ValueError("the H4.2 source selection changed")
    cal_titles = {words(t) for _, t, _ in calibration}
    cal_desc = {words(d) for _, _, d in calibration}
    desc = Counter(words(d) for _, _, d in all_test)
    stats, flags = {}, []
    for topic, group in zip(TOPICS, source, strict=True):
        test = group[12000:]
        pairs = [(words(t), words(d)) for _, t, d in test]
        same = np.array([repeats(t, d) for t, d in pairs]).reshape(160, 12, 4)
        flags.append(same)
        stats[topic] = {
            "n": len(test),
            "empty_descriptions": sum(not d for _, d in pairs),
            "equal_strings": sum(t == d for _, t, d in test),
            "equal_words": sum(t == d for t, d in pairs),
            "literal_substring": sum(t in d for _, t, d in test),
            "contiguous_words": int(same.sum()),
            "groups_with_some_repeats": int(same.any(axis=(1, 2)).sum()),
            "groups_without_repeats": int((~same.any(axis=(1, 2))).sum()),
            "test_descriptions_with_an_exact_duplicate": sum(desc[d] > 1 for _, d in pairs),
            "test_description_matches_calibration_title": sum(d in cal_titles for _, d in pairs),
            "test_description_matches_calibration_description": sum(d in cal_desc for _, d in pairs),
        }
    return {
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "test_descriptions": len(all_test), "unique_by_words": len(desc),
        "by_topic": stats,
    }, np.stack(flags)


def columns(a):
    """Order the four controls next to their candidate group."""
    return a.swapaxes(1, 2).reshape((-1, a.shape[1]) + a.shape[3:])


def abstentions(x, stat):
    if stat in ("dispersion", "raw_energy"):
        invalid = (x == x[:, :1]).all(axis=(1, 2))
    elif stat in ("semfield", "semfield_pl"):
        invalid = (x.sum(axis=1) == 0).all(axis=1)
    else:
        return 0
    return int(invalid.sum())


def bucket(mask, tp, fp):
    n = int(mask.sum())
    return {
        "groups": n, "tp": int(tp[mask].sum()), "negatives": 4 * n,
        "fp": int(fp[np.repeat(mask, 4)].sum()),
    }


def evaluate_topic(topic, title, leads, copied, seed, frozen, new_calibration):
    avoid = ~copied.any(axis=(1, 2))
    controls, hits, records = {}, {}, []
    for method in METHODS:
        key = key_for(seed, 384, 12, method)
        selected = choices(title, key, method)
        stat = statistic_id(method)
        original = frozen[topic, seed, method]
        if stat not in controls:
            controls[stat] = {}
            for condition in CONDITIONS:
                clean = columns(title if condition == "title" else leads)
                if condition.endswith("_delete_2"):
                    clean = transform(clean, "delete_2")
                controls[stat][condition] = scores(clean, seed, stat), abstentions(clean, stat)
            if new_calibration is not None:
                controls[stat]["cal"] = scores(new_calibration, seed, stat)
        for condition in CONDITIONS:
            marked = gather(title if condition == "title" else leads, selected)
            same = gather(copied, selected)
            if condition.endswith("_delete_2"):
                marked, same = transform(marked, "delete_2"), transform(same, "delete_2")
            pos = scores(marked, seed, stat)
            neg, rejected = controls[stat][condition]
            row = {
                "topic": topic, "seed": seed, "method": method, "condition": condition,
                "auroc": rank_auc(pos, neg), "abstain_pos": abstentions(marked, stat),
                "abstain_neg": rejected, "rates": {},
            }
            if condition != "title":
                row.update(selected_with_repeat=int(same.sum()), selected_entries=int(same.size))
            for alpha in ALPHAS:
                old = original["rates"][str(alpha)]
                t = old["threshold_strict_gt"]
                if new_calibration is not None and condition != "title":
                    t = empirical_threshold(controls[stat]["cal"], alpha)
                tp, fp = pos > t, neg > t
                if condition == "title":
                    assert old["tpr"]["k"] == tp.sum() and old["fpr"]["k"] == fp.sum()
                    assert abs(row["auroc"] - original["auroc"]) < 1e-12
                row["rates"][str(alpha)] = {
                    "strict_threshold": t, "tpr": rate(int(tp.sum()), len(tp)),
                    "fpr": rate(int(fp.sum()), len(fp)), "no_repeats": bucket(avoid, tp, fp),
                    "some_repeats": bucket(~avoid, tp, fp),
                }
                hits[method, condition, alpha] = tp
            records.append(row)
    return records, hits


def summary(records, hits):
    means = {}
    for m in METHODS:
        means[m] = {}
        for c in CONDITIONS:
            part = [r for r in records if r["method"] == m and r["condition"] == c]
            means[m][c] = {"auroc": float(np.mean([r["auroc"] for r in part]))}
            for alpha in ALPHAS:
                cells = [r["rates"][str(alpha)] for r in part]
                avg = {
                    col: float(np.mean([cell[col]["estimate"] for cell in cells]))
                    for col in ("tpr", "fpr")
                }
                for group in ("no_repeats", "some_repeats"):
                    n = sum(cell[group]["groups"] for cell in cells)
                    count = sum(cell[group]["tp"] for cell in cells)
                    avg[group + "_tpr"] = count / n if n else None
                    avg[group + "_n_sources"] = n // len(SEEDS)
                if m == "anchor_mean":
                    a, b = [np.concatenate(hits[k, c, alpha]) for k in ("dispersion", m)]
                    ids = np.tile(np.arange(320), len(SEEDS))
                    avg["free_center_minus_anchor_tpr"] = paired_delta(a, b, ids)
                means[m][c][str(alpha)] = avg
    return means


def may_continue(means, audit):
    primary = means["dispersion"]["description"]["0.01"]
    competitor = max(means[m]["description"]["0.01"]["tpr"] for m in ("semfield", "semfield_pl"))
    topics = list(audit["by_topic"].values())
    return (
        primary["tpr"] >= 0.20 and primary["fpr"] <= 0.02 and primary["tpr"] >= competitor - 0.10
        and primary["no_repeats_n_sources"] >= 30 and primary["no_repeats_tpr"] >= 0.15
        and sum(t["contiguous_words"] for t in topics) <= 0.05 * audit["test_descriptions"]
        and not any(
            t["test_description_matches_calibration_title"]
            or t["test_description_matches_calibration_description"]
            for t in topics
        )
    )


def run(args):
    data, _ = select(args.csv, (1, 4), 19680, 82180)
    groups = [data[1], data[4]]
    audit, copied = inspect(groups)
    if args.stage == "inspect":
        return audit
    if audit != json.loads(args.audit.read_text()):
        raise ValueError("the study needs the original reviewed row order and text diagnostics")
    reference = json.loads((Path(__file__).parent / "news.json").read_text())
    frozen = {
        (r["topic"], r["seed"], r["method"]): r
        for r in reference["by_topic_and_seed"] if r["condition"] == "original"
    }
    titles, digest = embed(
        [t for g in groups for _, t, _ in g], args.model, args.work / "all_titles.npz"
    )
    if digest != reference["metadata"]["cache_digest"]:
        raise ValueError("headline cache differs from H4.2")
    title = titles.reshape(2, 19680, 384)[:, 12000:].reshape(2, 160, 12, 4, 384)
    descriptions, desc_id = embed(
        [d for g in groups for _, _, d in g[12000:]], args.model, args.work / "leads.npz"
    )
    leads = descriptions.reshape(title.shape)
    if not np.allclose(np.linalg.norm(leads, axis=-1), 1.0, atol=1e-5):
        raise ValueError("expected unit description vectors")
    cal, cal_id = None, None
    if args.stage == "calibrated":
        transfer = json.loads(args.transfer.read_text())
        if not transfer["may_continue"] or transfer["lead_digest"] != desc_id:
            raise ValueError("additional calibration requires a successful fixed-threshold check")
        x, cal_id = embed(
            [d for g in groups for _, _, d in g[:12000]], args.model, args.work / "lead_cal.npz"
        )
        cal = x.reshape(2, 1000, 12, 384)
    entries, hits = [], {}
    for seed in SEEDS:
        for i, topic in enumerate(TOPICS):
            part, decisions = evaluate_topic(
                topic, title[i], leads[i], copied[i], seed, frozen,
                None if cal is None else cal[i],
            )
            entries.extend(part)
            for key, vec in decisions.items():
                hits.setdefault(key, []).append(vec)
            print(seed, topic, flush=True)
    means = summary(entries, hits)
    cosine = np.einsum("...d,...d->...", title, leads)
    return {
        "stage": args.stage, "headline_digest": digest, "lead_digest": desc_id,
        "calibration_lead_digest": cal_id, "text_audit": audit,
        "cosine_median": float(np.median(cosine)),
        "cosine_median_no_repeats": float(np.median(cosine[~copied])) if not copied.all() else None,
        "means": means, "by_topic_and_seed": entries,
        "may_continue": may_continue(means, audit) if cal is None else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inspect", "transfer", "calibrated"))
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--transfer", type=Path)
    cfg = p.parse_args()
    if cfg.stage != "inspect" and not all((cfg.model, cfg.work, cfg.audit)):
        p.error("embedding requires --model, --work and --audit")
    if cfg.stage == "calibrated" and cfg.transfer is None:
        p.error("additional calibration requires --transfer")
    result = run(cfg)
    cfg.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result.get("may_continue", result if cfg.stage == "inspect" else cfg.stage))
