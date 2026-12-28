"""Passage-level summaries, fixed-key diagnostics and randomized-key uncertainty."""
from __future__ import annotations

import numpy as np

from research.prose_choice.choice import power_limits
from research.prose_choice.pilot import A, F, FIXED, PER_SEED


def group(languages, selections, state, q, x, xs, timing):
    metrics = {}
    for lang, readings in languages.items():
        for method, cells in readings.items():
            for (length, kind), (p, refused) in cells.items():
                if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                    raise ArithmeticError("invalid p-value")
                scores = (p[:, None] <= np.array(A)[None]).astype(int)
                counts = scores[F:].reshape(F, PER_SEED, -1).sum(axis=1)
                metrics[lang, length, method, kind] = np.column_stack((
                    scores[:F], counts,
                )), int(refused[F:].sum()), int(refused[:F].sum())
    words = np.array([[len(word.split()) for word in row] for row in xs])
    cosine = np.einsum("md,mkd->mk", q, x)
    quality = {}
    for method, chosen in {**selections, "unmarked": state["unmarked"]}.items():
        picks = chosen[F:]
        quality[method] = np.array([
            float(words[np.arange(len(q)), picks].mean()),
            float(cosine[np.arange(len(q)), picks].mean()),
            *(np.bincount(picks.ravel(), minlength=4) / picks.size).tolist(),
        ])
    quality["all_choices"] = np.array([words.mean(), cosine.mean(), .25, .25, .25, .25])
    return {"metrics": metrics, "quality": quality, "time": timing}


def aggregate(raw, mode, metadata):
    rows = list(raw.values())
    n = len(rows)
    draws = F * PER_SEED
    order = np.random.default_rng(41071).integers(n, size=(9999, n))

    def estimate(means):
        lo, hi = np.quantile(means[order].mean(axis=-1), [.025, .975])
        return [round(float(t), 8) for t in (means.mean(), lo, hi)]

    def key(lang, length):
        return f"{lang}{length}"

    result, means, refusal = {}, {}, {}
    for address in rows[0]["metrics"]:
        lang, length, method, kind = address
        by_seed, fresh_refused, fixed_refused = zip(*(r["metrics"][address] for r in rows), strict=True)
        counts = np.stack(by_seed)
        table = result.setdefault(key(lang, length), {}).setdefault(method, {})
        table[kind] = {}
        for j, a in enumerate(A):
            series = counts[:, :, j+2]
            combined = series.sum(axis=-1)
            rates = combined / draws
            means[lang, length, method, kind, a] = rates
            record = {
                "count": int(combined.sum()), "rate_ci": estimate(rates),
                "fixed": counts[:, :, j].sum(axis=0).tolist(),
                "fresh_per_seed": series.sum(axis=0).tolist(),
            }
            if length == 6 and kind in ("marked", "unmarked"):
                record["per_passage"] = combined.tolist()
            table[kind][str(a)] = record
        refusal.setdefault(key(lang, length), {}).setdefault(method, {})[kind] = [
            sum(fresh_refused), sum(fixed_refused),
        ]
    comparison = {}
    for lang in metadata:
        for a in A:
            base = means[lang, 6, "p3", "marked", a]
            comparison.setdefault(lang, {})[str(a)] = {
                method: estimate(base - means[lang, 6, method, "marked", a])
                for method in result[key(lang, 6)] if method != "p3"
            }
    quality, timing = {}, {}
    for method in rows[0]["quality"]:
        stats = np.mean([r["quality"][method] for r in rows], axis=0)
        quality[method] = [round(float(t), 8) for t in stats]
    for metric in rows[0]["time"]:
        timing[metric] = float(sum(r["time"][metric] for r in rows) * 1e3 / n / (draws + F))
    words, cosine = quality["all_choices"][:2]
    en, panel = [means["en", 6, method, "marked", .01].mean() for method in ("p3", "panel")]
    gate = {
        "p3_en": float(en), "panel_en": float(panel),
        "translate": bool(en >= .15 or panel >= .85),
    }
    if "de" in metadata:
        for method in ("p3", "panel"):
            fp = max(means[l, 6, method, "unmarked", .01].mean() for l in ("en", "de"))
            de = means["de", 6, method, "marked", .01].mean()
            quality_ok = bool(
                abs(quality[method][0] / words - 1) <= .10 and quality[method][1] >= cosine - .02
            )
            gate.update({method + "_quality": quality_ok, method + "_de": float(de)})
            if method == "p3":
                diff, lower, _ = comparison["de"]["0.01"]["h9"]
                gate[method] = bool(
                    en >= .25 and de >= .15 and fp <= .017 and diff >= .03 and lower > 0 and quality_ok
                )
            else:
                gate[method] = bool(panel >= .90 and de >= .40 and fp <= .017 and quality_ok)
    return {
        "mode": mode,
        "gate": gate,
        "passages": list(raw),
        "keys": list(FIXED),
        "n_fresh": draws * n, "n_per_fixed_key": n, "n_per_fresh_series": PER_SEED * n,
        "metadata": metadata,
        "lookup_exact_en": {
            "comment": "Every positive and unmarked unit comes from the same public panel by design.",
            "fraction_of_units_found": {"positive": 1.0, "unmarked": 1.0},
        },
        "rate_ci_columns": ["estimate", "95% percentile lower by passage", "95% percentile upper"],
        "rates": result, "difference_p3_minus_other_marked": comparison,
        "refused_columns": ["fresh", "fixed"], "refused": refusal,
        "quality_columns": ["words", "cosine_with_source", "ASV", "BBE", "DBY", "DRA"],
        "quality": quality,
        "cpu_ms_per_paragraph_cached": timing,
        "limits": [power_limits(m, 4, a) for m in (4, 5, 6) for a in A],
    }

