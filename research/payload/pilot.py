"""S1 payload versus distortion at fixed source sets and fresh Gaussian keys."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import process_time, process_time_ns

import numpy as np
from scipy.optimize import linear_sum_assignment

from research.smooth.pilot import ALPHAS, COUNT, N, SEEDS, LABELS, edits
from wassermark import payload as p
from wassermark.evaluation import paired_delta


DRAWS = 64
ALL_LABELS = (*LABELS, "en_keep8", "de_keep8", "en_keep6", "de_keep6")
EXPECTED = {"n": 1014, "inputs_sha256": "967137b533d173c76e66fe386d178728e18cc0d2583242584c1a4bba19d6c83e"}


def load(root):
    if json.loads((root / "manifest.json").read_text()) != EXPECTED:
        raise ValueError("use only the pinned Multi30K validation cache")
    data = {}
    for lang in ("en", "de", "fr", "alt"):
        a = np.load(root / f"{lang}.npy", allow_pickle=False)
        if a.shape != (1014, 384) or not np.allclose(np.linalg.norm(a, axis=1), 1., atol=1e-5):
            raise ValueError("unexpected embedding shape or scale")
        data[lang] = a[:COUNT*N].reshape(COUNT, N, 384)
    return data


def order_all(source, keys, base, carrier):
    """Apply one assignment for each true field, shared across code variants."""
    if source is None:
        return None
    if carrier == "trend":
        return np.argsort(keys[:, 0] @ source.T, axis=1)
    # The optimization is invariant to adding a column-independent row
    # bias. Use H8's uncentered cost for an exact comparison with its solver.
    shape = "linear" if carrier == "smooth" else carrier
    pos = p.position_map(N, 6, shape)
    costs = (source @ keys.transpose(0, 2, 1)) @ pos.T
    orders = np.empty_like(base)
    for i, rows in enumerate(base):
        a, b = linear_sum_assignment(costs[i, rows], maximize=True)
        orders[i] = a[b.argsort()]
    if carrier != "smooth":
        cuts = np.flatnonzero(np.any(pos[:-1] != pos[1:], axis=1)) + 1
        for group in np.split(orders, cuts, axis=1):
            group.sort(axis=1)
    return np.take_along_axis(base, orders, axis=1)


def altered(order, keep, swap, shuffle):
    if order is None:
        return None
    if len(keep) < N:
        order = order[np.isin(order, keep)].reshape(len(order), len(keep))
        order = np.searchsorted(keep, order)
    if swap is not None:
        order = order[:, swap]
    if shuffle is not None:
        order = np.take_along_axis(order, shuffle, axis=1)
    if not np.all(np.sort(order, axis=1) == np.arange(len(keep))):
        raise ArithmeticError("item identity mismatch")
    return order


def score_all(rows, keys, order, carrier):
    """Evaluate the normalized inner product without building codebooks."""
    if order is None or rows is None:
        return np.full(len(keys), np.nan)
    c = p.basis(len(rows), carrier)
    dots = rows @ keys.transpose(0, 2, 1)
    selected = dots[np.arange(len(order))[:, None], order]
    numerator = np.einsum("bnk,nk->b", selected, c)
    if carrier == "left":
        gram = rows @ rows.T
        ordered = gram[order[:, :, None], order[:, None, :]]
        scale = np.sqrt(np.maximum(0, np.einsum("bij,ij->b", ordered, c @ c.T)))
    else:
        scale = np.linalg.norm(c)
    z = np.divide(numerator, scale, out=np.full_like(numerator, np.nan), where=scale > 1e-12)
    if np.isfinite(z[0]):
        exact = p.probes(rows[order[0]], keys[:1], carrier)
        if exact is None or abs(z[0] - exact[0]) > 1e-9:
            raise ArithmeticError("scalar score mismatch")
    return z


def plan(i, masks, swaps):
    # The additional partial channels use a fixed subset independent of
    # the true order, the message and all keys in every trial.
    reduced = np.random.default_rng([38112, i]).permutation(N)
    whole = np.arange(N)
    for label in ALL_LABELS:
        lang = label.split("_")[0]
        if lang not in {"de", "fr", "alt"}:
            lang = "en"
        keep = whole
        if label.endswith("delete"):
            keep = np.setdiff1d(whole, masks[i])
        if "_keep" in label:
            keep = np.sort(reduced[:int(label[-1])])
        swap = swaps[i] if label.endswith("adj") else None
        yield label, lang, keep, swap


def estimates(data):
    masks, _, swaps = edits()
    shape = (len(SEEDS), COUNT, DRAWS, 2)
    raw = {(carrier, label): np.full(shape, np.nan)
           for carrier in p.CARRIERS for label in ALL_LABELS}
    checks = 0
    for i, x in enumerate(data["en"]):
        tests = list(plan(i, masks, swaps))
        for carrier in p.CARRIERS:
            source = p.vectors(x, carrier)
            views = {name: p.vectors(data[lang][i, keep], carrier)
                     for name, lang, keep, _ in tests}
            for si, seed in enumerate(SEEDS):
                rng = np.random.default_rng([38113, seed, i])
                keys = rng.standard_normal((DRAWS, 6, x.shape[-1]))
                if carrier == "trend":
                    keys = keys[:, :1]
                identity = np.broadcast_to(np.arange(N), (DRAWS, N))
                base = rng.permuted(identity, axis=1)
                shuffle = rng.permuted(identity, axis=1)
                marked = order_all(source, keys, base, carrier)
                if marked is not None:
                    scalar = p.place(source[base[0]], keys[0], carrier)
                    np.testing.assert_array_equal(marked[0], base[0, scalar])
                    checks += 1
                for label, _, keep, swap in tests:
                    for side, order in enumerate((base, marked)):
                        perm = altered(order, keep, swap, shuffle if label == "shuffle" else None)
                        z = score_all(views[label], keys, perm, carrier)
                        raw[carrier, label][si, i, :, side] = z
    return raw, checks


def per_condition(values, carrier, label, rng):
    n = len(SEEDS) * COUNT * DRAWS
    null, positive = values.reshape(n, 2).T
    valid0, valid1 = np.isfinite(null), np.isfinite(positive)
    z0, z1 = np.nan_to_num(null), np.nan_to_num(positive)
    # Marginal null scores of non-transmitted templates are independent N(0,1).
    # Nest the first q-1 or M-1 draws only for the separate width comparisons.
    competitors = rng.standard_normal((n, 255))
    absmax = np.maximum.accumulate(np.abs(competitors[:, :127]), axis=1)
    other = np.maximum.accumulate(competitors, axis=1, out=competitors)
    for bits in range(1, 9):
        noise = rng.standard_normal((n, bits))
        noise0 = rng.standard_normal((n, bits))
        low = noise0 - noise0.mean(axis=1, keepdims=True) + z0[:, None] / np.sqrt(bits)
        for code in p.CODES:
            q = p.template_count(bits, code)
            if code == "independent":
                maximum = np.maximum(z0, other[:, q-2])
            elif code == "paired":
                maximum = np.abs(z0) if q == 1 else np.maximum(np.abs(z0), absmax[:, q-2])
            else:
                maximum = np.sum(np.abs(low), axis=1) / np.sqrt(bits)
            for alpha in ALPHAS:
                out = p.conditional_rates(z1, bits, alpha, code, noise=noise)
                out["fer"][~valid1] = 1.
                out["ber"][~valid1] = .5
                out["joint"][~valid1] = 0.
                out["detect"][~valid1] = 0.
                out.update(fpr=valid0 & (maximum >= p.cutoff(alpha, bits, code)),
                           skip_null=~valid0, skip_pos=~valid1)
                meta = dict(carrier=carrier, label=label, code=code, bits=bits, alpha=alpha)
                yield meta, {k: v.reshape(len(SEEDS), COUNT, DRAWS) for k, v in out.items()}


def average(meta, out, seed=None):
    trial = slice(None) if seed is None else SEEDS.index(seed)
    rates = {k: float(a[trial].mean()) for k, a in out.items()}
    tpr, joint, b = rates["detect"], rates["joint"], meta["bits"]
    miss = (tpr - joint) / tpr if tpr > 0 else None
    return dict(**meta, seed="all" if seed is None else seed, n=out["fer"][trial].size, **rates,
                wrong_accepted=miss, bits_per_item=b/N, useful_bits=b*(1-rates["fer"]),
                useful_detected_bits=b*joint)


def summarize(raw):
    summary, selected, groups, gate = [], [], {}, {}
    rng = np.random.default_rng(38114)
    for (carrier, label), tensor in raw.items():
        for meta, out in per_condition(tensor, carrier, label, rng):
            line = average(meta, out)
            summary.append(line)
            if meta["bits"] == 4:
                selected.extend(average(meta, out, seed) for seed in SEEDS)
            if meta["bits"] != 4 or meta["alpha"] != .01:
                continue
            if label == "de_delete":
                groups[carrier, meta["code"]] = 1 - out["fer"].mean(axis=(0, 2))
            if carrier == "smooth" and meta["code"] == "paired":
                gate[label] = line
    contrasts = {}
    for (carrier, code), other in groups.items():
        if (carrier, code) == ("smooth", "paired"):
            continue
        contrasts[carrier+"_"+code] = paired_delta(
            groups["smooth", "paired"], other, range(COUNT), seed=38115)
    de, lost, shuffle = [gate[name] for name in ("de", "de_delete", "shuffle")]
    check = {
        "fer": de["fer"] <= .05 and lost["fer"] <= .2,
        "ber": de["ber"] <= .03 and lost["ber"] <= .12,
        "joint": de["joint"] >= .65 and lost["joint"] >= .25,
        "fpr": max(de["fpr"], lost["fpr"]) <= .015,
        "shuffle": abs(shuffle["ber"] - .5) <= .03 and abs(1-shuffle["fer"]-1/16) <= .03,
    }
    diff = contrasts["step_paired"]
    decision = dict(checks=check, passed=all(check.values()), contrasts=contrasts,
                    smooth_improves=diff["delta"] >= .05 and diff["lo"] > 0,
                    main=gate)
    return summary, selected, decision


def timing(data):
    """Explicitly create all templates, encode and read from scratch."""
    rng = np.random.default_rng(38116)
    report = {}
    for code in p.CODES:
        for bits in (1, 4, 8):
            durations, clean_hits, translated_hits = [], 0, 0
            attempts = 0
            for x, y in zip(data["en"], data["de"], strict=True):
                a = int(rng.integers(1 << bits))
                t0 = process_time_ns()
                g = p.draw_templates(rng, bits, x.shape[-1], code=code)
                t1 = process_time_ns()
                order = p.encode(x, g, a, bits, code=code)
                t2 = process_time_ns()
                if order is None:
                    continue
                decoded = p.decode(x[order], g, bits, code=code)
                t3 = process_time_ns()
                durations.append([(t1-t0)/1e6, (t2-t1)/1e6, (t3-t2)/1e6])
                clean_hits += decoded.word == a
                translated = p.decode(y[order], g, bits, code=code)
                translated_hits += translated.word == a
                attempts += 1
                if translated.word is None:
                    continue
                field = p._word_field(g, a, bits, code)
                for observed, result in ((x[order], decoded), (y[order], translated)):
                    rows = p.vectors(observed)
                    scores = p.probes(rows, g)
                    full = p.probes(rows, field[None])[0]
                    if code == "paired":
                        dic = np.concatenate((scores, -scores[::-1]))
                    elif code == "independent":
                        dic = scores
                    else:
                        ids = np.arange(1 << bits)[:, None]
                        dic = (1 - 2*((ids >> np.arange(bits)) & 1)) @ scores / np.sqrt(bits)
                    if abs(dic[a] - full) > 1e-9 or result.word != np.argmax(dic):
                        raise ArithmeticError("codebook verification mismatch")
                    assert abs(result.pvalue - p.overall_pvalue(dic.max(), bits, code)) < 1e-10
            times = np.median(durations, axis=0).tolist()
            report[code+"_"+str(bits)] = dict(
                n=COUNT, attempts=attempts, clean_hits=int(clean_hits), translated_hits=int(translated_hits),
                bytes=int(g.nbytes), make_ms=times[0], encode_ms=times[1], decode_ms=times[2],
            )
    return report


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, out, raw_file=None):
    start = process_time()
    data = load(root)
    raw, checks = estimates(data)
    if raw_file:
        np.savez(raw_file, **{c+"_"+l: a for (c, l), a in raw.items()})
    print("S1 true scores done", len(raw), checks, flush=True)
    stats, by_seed, result = summarize(raw)
    print("S1 gates", result["checks"], "versus step", result["contrasts"]["step_paired"], flush=True)
    result["timing"] = timing(data)
    result.update(seeds=SEEDS, count=COUNT, trials=DRAWS, scalar_order_checks=checks,
                  input_sha256=EXPECTED["inputs_sha256"], cpu_s=process_time()-start)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "summary.csv", stats)
    write_csv(out / "by_seed.csv", by_seed)
    result["sha256"] = {name: hashlib.sha256((out/name).read_bytes()).hexdigest()
                        for name in ("summary.csv", "by_seed.csv")}
    (out / "pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--raw-file", type=Path)
    run(**vars(parser.parse_args()))
