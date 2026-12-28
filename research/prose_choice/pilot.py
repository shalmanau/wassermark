"""Fixed protocol for P3. All random seeds except the three common keys are passage-specific."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr

from research.contrast.batch_controls import baseline_choices, baseline_pvalues
from research.prose_choice.choice import (
    allocate, conditional, directions, feature, finite_test, gamma_pvalue, normal_readout,
    panel_hit, panel_readings, power_limits, read_text, unit,
)
from research.prose_choice.prepare import START, split
from wassermark.anchor import balanced_frame

FIXED = (2027, 2039, 2053)
F = len(FIXED)
PER_SEED = 64
A = (0.01, 0.001)
CHECKSUM = "29e30e150ea1ac526a29424b8c3f191f49ff8c60b4997b959213ce979469bccf"


def seeds_for(index):
    live = [int(s) for base in FIXED for s in
            np.random.default_rng([base, index, 101]).integers(1, 2**32, PER_SEED)]
    return [*FIXED, *live]


def priors(index, m, d):
    seeds = seeds_for(index)
    n = len(seeds)
    label = np.stack([np.random.default_rng([s, 111]).integers(4, size=m) for s in seeds])
    other = np.stack([np.random.default_rng([s, 112]).integers(4, size=m) for s in seeds])
    ranks = np.stack([np.random.default_rng([s, 113]).random((m, 4)).argsort(-1) for s in seeds])
    draws = np.random.default_rng([index, 114]).integers(4, size=(n, m, 4))
    best = np.take_along_axis(ranks, draws, axis=2).argmax(-1)
    winner = np.take_along_axis(draws, best[..., None], axis=2)[..., 0]
    unmarked = np.random.default_rng([index, 115]).integers(4, size=(n, m))
    unmarked[:F] = unmarked[0]
    return {
        "seed": seeds, "g": np.stack([directions(s, m, d) for s in seeds]),
        "label": label, "other": other, "ranks": ranks, "winner": winner,
        "unmarked": unmarked, "source": np.full_like(unmarked, 4),
    }


def select_all(index, x, q, state, timing, gate_only):
    g = state["g"]
    delta = x - q[:, None]
    v = feature(x, q[:, None])

    def assignment(weight, quota):
        return np.stack([allocate(weight, key, np.random.default_rng([index, seed, 121]), quota)
                         for key, seed in zip(g, state["seed"], strict=True)])

    t = process_time()
    p3 = assignment(v, 4)
    timing["assign_s"] = process_time() - t
    selections = {"p3": p3, "panel": state["label"]}
    if gate_only:
        return selections
    b, aux = [np.stack(parts) for parts in zip(*(balanced_frame(r) for r in x), strict=True)]
    h = np.random.default_rng([index, 122]).standard_normal((*g.shape[:2], 4))
    z = np.einsum("mid,bmd->bmi", b, g) + np.einsum("mij,bmj->bmi", aux, h)
    h9 = z.argmax(axis=-1)
    selections.update({
        "p3_quota1": assignment(v, 1),
        "p3_normal": p3,
        "blind": assignment(x, 4),
        "max": np.einsum("mid,bmd->bmi", v, g).argmax(axis=-1),
        "h9": h9, "h9_raw": h9,
        "max_raw": np.einsum("mid,bmd->bmi", x, g).argmax(axis=-1),
        "semfield": baseline_choices(x, g, "semfield"),
        "semfield_delta": baseline_choices(delta, g, "semfield"),
        "panel_hits": state["label"], "iid_finite": state["winner"],
    })
    return selections


def valid_strings(texts):
    """Translation always ends in a delimiter. A split can only increase the count."""
    count = np.empty(texts.shape, dtype=int)
    for pos, t in np.ndenumerate(texts):
        if not t or split(f"{t} End.")[-1] != "End.":
            raise ValueError("unsplit boundary invalidates the parsing shortcut")
        count[pos] = len(split(t))
        if count[pos] == 1 and split(t) != [t]:
            raise ValueError("single-unit text changed under parsing")
    return count == 1


def evaluate(index, lang, x, q, y, observed_text, state, selections, timing):
    g = state["g"]
    n, m = g.shape[:2]
    all_ids = np.arange(n)[:, None]
    pos = np.arange(m)
    valid = valid_strings(observed_text)
    marker = state["label"]
    relative = feature(y, q[:, None])
    absolute = feature(y)
    delta = y - q[:, None]
    similarity, nearest = panel_readings(x, y)
    z = {name: np.einsum("mid,bmd->bmi", arr, g)
         for name, arr in (("relative", relative), ("absolute", absolute))}
    result = {}
    for method, marked in selections.items():
        negative = {"unmarked": state["unmarked"]}
        if lang == "en":
            negative["source"] = state["source"]
        if method in ("panel", "panel_hits"):
            negative["wrong_key"] = marked
        readings = {}
        for case, pick in (("marked", marked), *negative.items()):
            # For the wrong-key check, the chosen text stays fixed.
            target = state["other"] if case == "wrong_key" else marker
            good = valid[pos, pick]
            for length in (4, 5, m) if lang == "en" else (m,):
                if length != m and method not in ("p3", "panel", "iid_finite", "blind"):
                    continue
                t = process_time()
                if method in ("panel", "panel_hits"):
                    if method == "panel":
                        val = conditional(similarity[pos, pick][:, :length], target[:, :length])
                    else:
                        val = panel_hit(nearest[pos, pick], target, 4)
                elif method == "iid_finite":
                    hit = nearest[pos, pick]
                    rank = state["ranks"][all_ids, pos, hit]
                    val = finite_test(rank[:, :length])
                elif method.startswith("semfield"):
                    val = baseline_pvalues(y if method == "semfield" else delta, g, "semfield", pick)
                elif method in ("h9_raw", "max_raw"):
                    val = normal_readout(delta, g, pick)
                else:
                    weights = "absolute" if method == "blind" else "relative"
                    scores = z[weights][all_ids, pos, pick][:, :length]
                    if method in ("h9", "p3_normal"):
                        val = ndtr(-scores.sum(axis=1) / np.sqrt(length))
                    else:
                        val = gamma_pvalue(scores)
                used = good[:, :length].all(axis=1)
                val = np.where(used, val, 1.0)
                if (case, length) == ("marked", m):
                    timing[f"score_{lang}_{method}_s"] = process_time() - t
                readings[length, case] = (val, ~used)
        result[method] = readings
    return result


def spot_check(x_str, q_str, y_str, q, y, state, selections, measurements):
    """Compare direct text-only and source-aided reading to cached batch arithmetic."""
    lookup = {str(t): v for row, vectors in zip(y_str, y, strict=True)
              for t, v in zip(row, vectors, strict=True)}
    lookup.update({str(t): v for t, v in zip(q_str, q, strict=True)})

    class Cache:
        @staticmethod
        def encode(segments):
            return np.stack([lookup[part] for part in segments])

    for name in ("p3", "blind"):
        if name not in selections:
            continue
        for i in range(F):
            text = " ".join(y_str[np.arange(len(y)), selections[name][i]])
            source = " ".join(q_str) if name == "p3" else None
            actual = read_text(text, state["seed"][i], Cache(), source=source, expected=len(y))
            expected = measurements[name][len(y), "marked"][0][i]
            if not np.isclose(actual, expected, rtol=1e-10, atol=1e-9):
                raise ArithmeticError((name, actual, expected, text))


def load(root, lang):
    metadata = json.loads((root / f"{lang}.json").read_text())
    if metadata["panel_sha256"] != CHECKSUM:
        raise ValueError("unexpected source panel")
    with np.load(root / f"{lang}.npz", allow_pickle=False) as data:
        return data["texts"], unit(data["vectors"]), metadata


def run(root, output, mode):
    gate_only = mode == "gate"
    s, v, info_en = load(root, "en")
    inputs = {"en": (s, v)}
    metadata = {"en": info_en}
    if mode == "all":
        t, w, info_de = load(root, "de")
        inputs["de"] = (t, w)
        metadata["de"] = info_de
    seeds = [s for index in range(len(START)) for s in seeds_for(index)[F:]]
    if len(set(seeds + list(FIXED))) != len(seeds) + F:
        raise ValueError("a common key has leaked into the fresh-key trials")
    raw = {}
    for index, name in enumerate(START):
        q, x = v[index, :, 0], v[index, :, 1:]
        qs, xs = s[index, :, 0], s[index, :, 1:]
        state = priors(index, len(q), x.shape[-1])
        timing = {}
        selections = select_all(index, x, q, state, timing, gate_only)
        languages, stamps = {}, {}
        if not gate_only:
            from research.prose_choice.stamp import simulate
            stamps = simulate(index, q, x, {k: a[1][index] for k, a in inputs.items()}, state)
        for lang, (ss, vs) in inputs.items():
            phrases = ss[index]
            y = vs[index]
            if lang == "en":
                phrases = np.concatenate((phrases[:, 1:], phrases[:, :1]), axis=1)
                y = np.concatenate((y[:, 1:], y[:, :1]), axis=1)
            measures = evaluate(index, lang, x, q, y, phrases, state, selections, timing)
            spot_check(xs, qs, phrases, q, y, state, selections, measures)
            if not gate_only:
                valid = valid_strings(phrases)
                cases = {}
                for case, (p, pick) in stamps[lang].items():
                    used = valid[np.arange(len(q)), pick].all(axis=1)
                    cases[len(q), case] = (np.where(used, p, 1.0), ~used)
                measures["semstamp"] = cases
            languages[lang] = measures
        if not gate_only:
            selections["semstamp"] = stamps["en"]["marked"][1]
        from research.prose_choice.report import group
        raw[name] = group(languages, selections, state, q, x, xs, timing)
    from research.prose_choice.report import aggregate
    out = aggregate(raw, mode, metadata)
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("gate", out["gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("gate", "en", "all"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output, args.mode)

