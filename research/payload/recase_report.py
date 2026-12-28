"""Reproduce the two locked S1d analyses. Publish counts and paired intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wassermark.evaluation import holm_adjust, mcnemar_exact, paired_delta, rate
from . import canonical_data as base
from .canonical_controls import ALPHAS
from .canonical_experiment import MISS, REFUSED, TIE
from .live import COUNT, SEEDS
from .recase import VIEWS
from .recase_data import CONFIRM, HELD
from .recase_experiment import CHANNELS, COMBOS


def load(folder):
    run = json.loads((folder / "run.json").read_text())
    path = folder / "observations.npz"
    stage = run["stage"]
    if stage not in ("pilot", "deu") or stage != folder.name or base.sha(path) != run["data_sha256"]:
        raise ValueError("S1d stage or array checksum differs")
    expected = list(COMBOS if stage == "pilot" else CONFIRM)
    if (run["modes"], run["seeds"], run["alpha"]) != (expected, list(SEEDS), list(ALPHAS)):
        raise ValueError("S1d axes changed")
    run["inputs"] = json.loads((folder / "views.json").read_text())
    with np.load(path, allow_pickle=False) as pack:
        y, geometry, truth = pack["y"], pack["geometry"], pack["truth"]
        run.update(cpu_s=float(pack["cpu_s"]), direct_api_comparisons=int(pack["checks"]))
    n, width = (COUNT, MISS) if stage == "pilot" else (HELD, 1)
    if (truth.shape != (n, width) or geometry.shape != (n, len(expected), 2)
            or y.shape != (n, len(SEEDS), width, len(expected), len(CHANNELS), 2, len(ALPHAS))):
        raise ValueError("S1d received unexpected data dimensions")
    if (np.any((y < 0) | (y > REFUSED)) or np.any(y[..., 0, :] == REFUSED)
            or np.any((truth < 0) | (truth >= MISS))
            or np.any((y[..., 1] < MISS) & (y[..., 0] != y[..., 1]))):
        raise ValueError("S1d received invalid decisions")
    output = {"run": run, "geometry": {}, "metrics": {}}
    for vi, mode in enumerate(expected):
        good = geometry[:, vi, :]
        good = good[np.isfinite(good).all(axis=1)]
        output["geometry"][mode] = dict(n=len(good), cosine=float(good[:, 0].mean()),
                                        polar=float(good[:, 1].mean()))
    return output, truth, y


def rates(obs, truth, single):
    alarm, claim = obs[..., 0], obs[..., 1]
    matches = claim == truth
    accepted = (claim < MISS) | (claim == TIE)
    service = truth == 16
    row = dict(n=truth.size, refusals=int((claim == REFUSED).sum()),
               ambiguous=int((claim == TIE).sum()), null_ambiguous=int((alarm == TIE).sum()),
               wrong=int(((claim < MISS) & ~matches).sum()),
               correct=int(matches.sum()), detections=int(accepted.sum()),
               null_alarms=int(((alarm < MISS) | (alarm == TIE)).sum()),
               service_n=int(service.sum()), service_correct=int(matches[service].sum()),
               numeric_n=int((~service).sum()), numeric_correct=int(matches[~service].sum()))
    assert row["correct"] + row["wrong"] + row["ambiguous"] == row["detections"]
    for key, name in (("tpr", "detections"), ("fpr", "null_alarms"), ("joint", "correct")):
        row[key] = row[name]/row["n"]
        if single:
            row[key+"_ci"] = rate(row[name], row["n"])
    return row


def summarize(output, truth, y):
    modes = output["run"]["modes"]
    pilot = output["run"]["stage"] == "pilot"
    selectors = {str(seed): [i] for i, seed in enumerate(SEEDS)}
    if pilot:
        selectors["all"] = list(range(len(SEEDS)))
    for label, picks in selectors.items():
        subset = y[:, picks]
        reference = np.broadcast_to(truth[:, None, :], subset.shape[:3])
        tables = output["metrics"][label] = {}
        for ai, alpha in enumerate(ALPHAS):
            by_attack = tables[str(alpha)] = {}
            for ci, attack in enumerate(CHANNELS):
                by_attack[attack] = {view: rates(subset[..., vi, ci, :, ai], reference, not pilot)
                                     for vi, view in enumerate(modes)}
    if pilot:
        audit(output)
    marked = y.take(selectors["all" if pilot else "2027"], axis=1)
    return {attack: {mode: (marked[:, :, :, vi, ci, 1, 0]
                             == truth[:, None]).mean(axis=(1, 2)) for vi, mode in enumerate(modes)}
            for ci, attack in enumerate(CHANNELS)}


def audit(output):
    """Stop before inference unless both historical endpoints are reproduced."""
    tested = 0
    for view, path in (("raw", "live.json"), ("C", "canonical_pilot.json")):
        prev = json.loads((base.HERE / "results" / path).read_text())
        for label, rows in output["metrics"].items():
            old = prev["summary"] if label == "all" else prev["per_seed"][label]
            for attack in CHANNELS:
                for key, val in rows["0.01"][attack][view].items():
                    if old[attack][key] != val:
                        raise ArithmeticError(f"S1d {view} differs on {label}/{attack}/{key}")
                    tested += 1
    output["reference_checks_passed"] = tested


def factors(results):
    """Average four pairs per main effect. Repeated trials share one group."""
    effects = {}
    conditional = {}
    for letter in "FPN":
        paired = {}
        for a in VIEWS:
            if letter in a:
                b = a.replace(letter, "") or "C"
                paired[a+"-"+b] = results[a] - results[b]
        if len(paired) != 4:
            raise ArithmeticError("expected four contrasts for a factorial main effect")
        effects[letter] = np.mean(list(paired.values()), axis=0)
        conditional.update({k: float(v.mean()) for k, v in paired.items()})
    return effects, conditional


def pilot_report(output, joint):
    family = {}
    conditional = {}
    for attack, rates_by_mode in joint.items():
        effects, conditional[attack] = factors(rates_by_mode)
        contrasts = {"FPN-C": rates_by_mode["FPN"]-rates_by_mode["C"],
                     "FPN-FP": rates_by_mode["FPN"]-rates_by_mode["FP"], **effects}
        if attack == "de":
            family = {k: paired_delta(v, np.zeros_like(v), range(COUNT), seed=38233,
                                       draws=20_000, confidence=.99) for k, v in contrasts.items()}
        else:
            output["delete_deltas"] = {k: float(v.mean()) for k, v in contrasts.items()}
    active, noun = family["FPN-C"], family["FPN-FP"]
    stats = output["metrics"]["all"]["0.01"]
    conditions = dict(primary_gain=active["delta"] >= .05, lower=active["lo"] > 0,
                      deletion=output["delete_deltas"]["FPN-C"] >= -.03,
                      fpr=max(stats[k]["FPN"]["fpr"] for k in CHANNELS) <= .02)
    passed = all(conditions.values())
    output.update(family=family, conditional=conditional, criteria=conditions,
                  noun_specific=passed and noun["delta"] >= .03 and noun["lo"] > 0)
    output["continue"] = passed


def out_of_sample(output, joint):
    conditions = output["metrics"]["2027"]["0.01"]["de"]
    family = {}
    for name in ("C", "FP"):
        a, b = joint["de"]["FPN"], joint["de"][name]
        result = paired_delta(a, b, range(HELD), seed=38234, draws=10_000, confidence=.975)
        result["mcnemar"] = mcnemar_exact(a, b, range(HELD))
        family["FPN-"+name] = result
    adjusted = holm_adjust([r["mcnemar"]["p"] for r in family.values()])
    for row, p, bound in zip(family.values(), adjusted, (.05, .03), strict=True):
        row["holm"] = float(p)
        row["confirmed"] = (row["delta"] >= bound and row["lo"] > 0 and
                            row["holm"] < .05 and conditions["FPN"]["fpr"] <= .02)
    output["family"] = family
    output["delete_deltas"] = {
        "FPN-"+k: float((joint["de_delete"]["FPN"] - joint["de_delete"][k]).mean())
        for k in ("C", "FP")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--deu", action="store_true")
    args = parser.parse_args()
    stage = "deu" if args.deu else "pilot"
    args.results.mkdir(parents=True, exist_ok=True)
    if args.deu and not json.loads((args.results / "recase_pilot.json").read_text())["continue"]:
        raise ValueError("trial does not meet the pilot gate")
    output, truth, y = load(args.cache / "s1d" / stage)
    joint = summarize(output, truth, y)
    (out_of_sample if args.deu else pilot_report)(output, joint)
    base.save(args.results / f"recase_{stage}.json", output)
    for attack, views in output["metrics"]["2027" if args.deu else "all"]["0.01"].items():
        for view, row in views.items():
            print(attack, view, *(row[k] for k in ("correct", "detections", "null_alarms", "n")))
    print(output["family"])
    print("S1d development gate:", output.get("continue"), flush=True)


if __name__ == "__main__":
    main()
