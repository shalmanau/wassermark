"""Passage-level paired uncertainty and predeclared transfer gate."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from research.prose_choice.transfer.evaluate import B, COMMON, CUT, FIXED, FRESH, SERIES


def summarize(rows, base, independent):
    n = len(rows)
    order = np.random.default_rng(53361).integers(n, size=(9999, n))
    slices = {str(seed): slice(i*COMMON, (i+1)*COMMON) for i, seed in enumerate(FIXED)}
    slices["fresh"] = slice(CUT, None)
    operating = (.01, .001)
    lengths = {"fresh": n*FRESH*len(SERIES), "per_fixed_key": n*COMMON}
    contrasts, quality, changes, rates, paired = {}, {}, {}, {}, {}
    observations = {}
    timing = {}

    def boot(per_passage):
        a, b = np.quantile(per_passage[order].mean(axis=-1), [.025, .975])
        return [round(float(z), 8) for z in (per_passage.mean(), a, b)]

    for model in rows[0]:
        vals = [row[model] for row in rows]
        shifts = float(np.mean([r["contrast"] for r in vals]))
        contrasts[model] = {
            "known_boundaries": shifts,
            "slope": [float((1 - 1/B) * np.sqrt(6) * norm.pdf(norm.isf(a)) * shifts)
                      for a in operating],
        }
        total_rounds = CUT + len(SERIES)*FRESH
        timing[model] = float(sum(r["sender_cpu_s"] for r in vals) * 1000 / n / total_rounds)
        details = np.stack([r["quality"] for r in vals])
        quality[model] = {
            label: details[:, section].mean(axis=(0, 1)).tolist() for label, section in slices.items()
        }
        readings = {k: np.stack([r["scores"][k] for r in vals]) for k in vals[0]["scores"]}
        changes[model] = {
            case: int((readings["size_de", case][:, CUT:] != 6).sum())
            for case in ("positive", "control")
        }
        for lang in ("en", "de", "known"):
            table = rates.setdefault(lang, {}).setdefault(model, {})
            for label, section in slices.items():
                entry = {}
                for case in ("positive", "control"):
                    t = readings[lang, case][:, section]
                    count = np.stack([(ndtr(-t) <= a).sum(axis=1) for a in operating], axis=1)
                    observations[lang, model, label, case] = count / t.shape[1]
                    entry[case] = {
                        "count": count.sum(axis=0).tolist(),
                        "mean_score": float(t.mean()),
                        "rate_ci": [boot(c/t.shape[1]) for c in count.T],
                    }
                    if label == "fresh":
                        series = t.reshape(n, len(SERIES), FRESH)
                        entry[case]["per_seed"] = [
                            (ndtr(-series) <= a).sum(axis=(0, 2)).tolist() for a in operating
                        ]
                    if model in ("transfer", "raw") and label in ("fresh", str(FIXED[0])):
                        entry[case]["counts_by_passage"] = count.tolist()
                table[label] = entry
    quality["all_choices"] = base.mean(axis=0).tolist()
    for lang in rates:
        for label in slices:
            t = observations[lang, "transfer", label, "positive"]
            diffs = {}
            for model in rows[0]:
                if model == "transfer":
                    continue
                delta = t - observations[lang, model, label, "positive"]
                diffs[model] = [boot(x) for x in delta.T]
            paired.setdefault(lang, {})[label] = diffs

    def mean(lang, kind):
        return float(observations[lang, "transfer", "fresh", kind][:, 0].mean())

    fixed = [paired["de"][str(s)]["raw"][0][0] for s in FIXED]
    advantage, low, _ = paired["de"]["fresh"]["raw"][0]
    words, cosine = quality["transfer"]["fresh"]
    origin, expected = quality["all_choices"]
    fp = max(independent["readings"][lang]["transfer"][str(FIXED[0])]["fp"][0]
             for lang in ("en", "de"))
    count = independent["preprocessing"]["count"]
    gate = {
        "english": mean("en", "positive") >= .08,
        "german": mean("de", "positive") >= .05,
        "improvement": advantage >= .02 and low > 0,
        "fixed": bool(fixed[0] >= 0 and np.mean(fixed) > 0),
        "false_positives": max(mean(lang, "control") for lang in ("en", "de")) <= .017,
        "independent_fp": fp <= (8 if count == 256 else .015 * count),
        "quality": abs(words/origin - 1) <= .1 and cosine - expected >= -.02,
    }
    gate["proceed"] = all(gate.values())
    return {
        "gate": gate, "paragraphs": n, "trials": lengths, "common_seeds": list(FIXED),
        "fresh_series": list(SERIES), "operating_points": list(operating),
        "ci_columns": ["estimate", "95% lower by passage", "95% upper by passage"],
        "rates": rates, "transfer_minus_other_tpr": paired,
        "independent_null": independent, "changed_de_count_fresh": changes,
        "local_contrast": contrasts, "quality_columns": ["words", "cosine_with_source"],
        "quality": quality, "cached_choice_cpu_ms_per_paragraph": timing,
    }

