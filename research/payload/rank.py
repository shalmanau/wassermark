"""S1r exact ranks on the same Multi30K validation carriers as S1."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time, process_time_ns

import numpy as np

from research.smooth.pilot import ALPHAS, COUNT, N, SEEDS, edits
from research.payload.pilot import DRAWS, EXPECTED, altered, load, order_all, plan, write_csv
from wassermark import payload as p
from wassermark.evaluation import paired_delta


LABELS = ("en", "de", "de_delete", "de_adj", "shuffle", "de_keep8", "de_keep6")
SIZES = {"de_keep8": 8, "de_keep6": 6, "de_delete": 9}
PRACTICAL = ("gaussian", "sphere", "rank", "rank_both")


def timed_ranks(costs, variant):
    ranks, times = [], []
    for c in costs:
        tic = process_time_ns()
        rank = p.order_rank(c, variant)
        times.append((process_time_ns() - tic) / 1e6)
        ranks.append(rank or 0)
    return np.asarray(ranks), np.asarray(times)


def score_group(data, i, masks, swaps):
    """Replay the S1 choices exactly. Save scalar sufficient statistics only."""
    x = data["en"][i]
    source = p.vectors(x)
    views = {}
    tests = [row for row in plan(i, masks, swaps) if row[0] in LABELS]
    for label, lang, keep, swap in tests:
        views[label] = p.vectors(data[lang][i, keep])
    if source is None or any(v is None for v in views.values()):
        raise ArithmeticError("the primary S1 run reported no abstentions")
    entries = {}
    for seed in SEEDS:
        rng = np.random.default_rng([38113, seed, i])
        keys = rng.standard_normal((DRAWS, 6, x.shape[-1]))
        identity = np.broadcast_to(np.arange(N), (DRAWS, N))
        perm = rng.permuted(identity, axis=1)
        scramble = rng.permuted(identity, axis=1)
        marked = order_all(source, keys, perm, "smooth")
        for label, lang, keep, swap in tests:
            sub = altered(marked, keep, swap, scramble if label == "shuffle" else None)
            tables = views[label] @ keys.transpose(0, 2, 1)
            y = tables[np.arange(DRAWS)[:, None], sub]
            c = p.basis(len(keep))
            costs = c @ y.transpose(0, 2, 1)
            z = (y*c).sum(axis=(1, 2)) / np.linalg.norm(c)
            sphere = p.spherical_scores(y)
            rank, ms = timed_ranks(costs, "auto")
            out = dict(gaussian=z, sphere=sphere, rank=rank, ms=ms)
            if len(keep) == N:
                out["halves"], out["ms_halves"] = timed_ranks(costs, "halves")
                if label == "de":
                    out["full"], out["ms_full"] = timed_ranks(costs[:1], "full")
            if label == "en":
                if not all(np.all(out[k] == 1) for k in ("rank", "halves")):
                    raise ArithmeticError("clean maximum failed to rank first")
            for key, val in out.items():
                entries.setdefault(label + "__" + key, []).append(val)
    return {k: np.stack(v) for k, v in entries.items()}


def cache_id():
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(p.__file__), Path(__file__).with_name("pilot.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def evaluate(data, cache, stop):
    masks, _, swaps = edits()
    patch = cache / cache_id()
    patch.mkdir(exist_ok=True, parents=True)
    stats, cpu = {}, 0.
    for i in range(COUNT):
        if stop and stop.exists():
            print("Stopping before group", i, flush=True)
            return None
        file = patch / f"group-{i:02}.npz"
        if not file.exists():
            t0 = process_time()
            out = score_group(data, i, masks, swaps)
            tmp = file.with_suffix(".partial.npz")
            np.savez(tmp, **out, elapsed=process_time()-t0)
            tmp.replace(file)
        with np.load(file, allow_pickle=False) as pack:
            cpu += float(pack["elapsed"])
            for name in pack.files:
                if name != "elapsed":
                    stats.setdefault(name, []).append(pack[name])
        if i == 0 or (i+1) % 7 == 0:
            print("Rank groups", i+1, "of", COUNT, "CPU", round(cpu, 1), flush=True)
    return {k: np.stack(v, axis=1) for k, v in stats.items()}, cpu


def analyze_one(values, m, method, bits, alpha):
    both = method == "rank_both"
    if method in ("gaussian", "sphere"):
        result = p.conditional_rates(values, bits, alpha)
        info = dict(size=None, cutoff=None, fpr=alpha, skipped=0)
    else:
        size = p.rank_size(m, {"halves": "halves", "full": "full"}.get(method, "auto"))
        h = p.rank_cutoff(alpha, size, bits, both_nulls=both)
        null = p.rank_pvalue(h, size, bits)
        valid = values > 0
        result = p.conditional_rank_rates(np.maximum(1, values), size, bits, alpha, both_nulls=both)
        for k, w in {"fer": 1., "ber": .5, "joint": 0., "detect": 0.}.items():
            result[k][~valid] = w
        info = dict(size=size, cutoff=h, fpr=null, skipped=int((~valid).sum()))
    means = {k:float(v.mean()) for k, v in result.items()}
    row = dict(n=values.size, **info, **means)
    row["wrong_accepted"] = (1 - means["joint"] / means["detect"]) if means["detect"] else None
    return row, {k: v.mean(axis=(0, 2)) for k, v in result.items()}


def analyze(stats, original=None):
    rows, main, paired, timed, subset = [], {}, {}, {}, {}
    max_z_diff = 0.
    for label in LABELS:
        m = SIZES.get(label, N)
        z = stats[label+"__gaussian"]
        if original is not None:
            first = original["smooth_"+label][..., 1]
            err = float(np.max(np.abs(first - z)))
            if err > 1e-8:
                raise ArithmeticError(f"different S1 orders for {label}")
            max_z_diff = max(err, max_z_diff)
        method_list = list(PRACTICAL)
        if m == N:
            method_list.append("halves")
        if label == "de":
            for k in ("ms", "ms_halves", "ms_full"):
                sample = stats[label+"__"+k][:, :, :1]
                timed[k] = {"median": float(np.median(sample)), "p95":float(np.quantile(sample,.95))}
        for name in method_list:
            key = "rank" if name == "rank_both" else name
            values = stats[label+"__"+key]
            for bits in range(1, 9):
                for alpha in ALPHAS:
                    rates, groups = analyze_one(values, m, name, bits, alpha)
                    line = dict(method=name,label=label,bits=bits,alpha=alpha,**rates)
                    rows.append(line)
                    if bits == 4 and alpha == .01:
                        main.setdefault(label, {})[name] = line
                        paired[label, name] = groups
        if label == "de":
            for name in (*method_list, "full"):
                key = "rank" if name == "rank_both" else name
                values = stats[label+"__"+key][:, :, :1]
                subset[name] = {a:analyze_one(values, m, name, 4, a)[0] for a in ALPHAS}
    contrasts = {}
    for label in ("de", "de_delete"):
        contrasts[label] = {}
        for name in main[label]:
            if name == "gaussian":
                continue
            a, b = paired[label, name], paired[label, "gaussian"]
            contrasts[label][name] = {
                "accepted": paired_delta(a["joint"], b["joint"], range(COUNT), seed=38118),
                "mandatory": paired_delta(b["fer"], a["fer"], range(COUNT), seed=38118),
            }
    gain = contrasts["de_delete"]["rank"]["accepted"]
    speedup = timed["ms_full"]["median"] / timed["ms"]["median"]
    checks = {
        "joint_gain": gain["delta"] >= .05 and gain["lo"] > 0.,
        "mandatory_de": contrasts["de"]["rank"]["mandatory"]["delta"] >= -.03,
        "mandatory_de_lost": contrasts["de_delete"]["rank"]["mandatory"]["delta"] >= -.03,
        "joint_de": contrasts["de"]["rank"]["accepted"]["delta"] >= -.03,
        "speed": speedup >= 5,
    }
    meta = dict(checks=checks, passed=all(checks.values()),
                sphere_gain=contrasts["de_delete"]["sphere"]["accepted"]["delta"] >= .03,
                same_z_error=max_z_diff if original is not None else None, contrasts=contrasts,
                subsample_de=subset, main=main, cpu_ms_one_table=timed, speedup=speedup)
    return rows, meta


def explicit_times(data):
    masks, _, _ = edits()
    rng = np.random.default_rng(38120)
    timing = {"de": [], "de_delete": []}
    for i, x in enumerate(data["en"]):
        g = p.draw_templates(rng, 4, 384)
        priority = rng.permutation(8)
        msg = int(rng.integers(16))
        order = p.encode(x, g, msg, 4)
        for label in timing:
            subset = order if label == "de" else order[~np.isin(order, masks[i])]
            y = data["de"][i, subset]
            t = process_time_ns()
            read = p.decode_ranked(y, g, 4, priority)
            timing[label].append((process_time_ns()-t)/1e6)
            if read.word is None:
                raise ArithmeticError("numerical tie in direct reading")
            assert 0 < read.pvalue <= 1
    return {k:dict(n=len(v), median=float(np.median(v)), p95=float(np.quantile(v, .95)))
            for k, v in timing.items()}


def run(root, out, cache, compare=None, stop=None):
    data = load(root)
    result = evaluate(data, cache, stop)
    if result is None:
        return
    stats, cpu = result
    begin = process_time()
    if compare:
        with np.load(compare, allow_pickle=False) as earlier:
            rows, summary = analyze(stats, earlier)
    else:
        rows, summary = analyze(stats)
    summary.update(explicit_dictionary_ms=explicit_times(data), source=EXPECTED,
                   seeds=SEEDS, trials=DRAWS, groups=COUNT)
    summary["cpu_s"] = cpu + process_time() - begin
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "rank.csv", rows)
    summary["sha256"] = hashlib.sha256((out/"rank.csv").read_bytes()).hexdigest()
    (out / "rank.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["checks"], summary["contrasts"]["de_delete"]["rank"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("cache", type=Path)
    args.add_argument("--compare", type=Path)
    args.add_argument("--stop", type=Path)
    run(**vars(args.parse_args()))
