"""S1e. Reuse S1d vector matrices and verify the previous live decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.assignment import design
from wassermark import live_mark as app
from wassermark import rank17 as production
from .canonical_controls import ALPHAS, Hit, from_app, rank17
from .canonical_data import HERE, N, save, sha
from .canonical_experiment import MISS, REFUSED, code
from .live import SEEDS
from .recase_data import CONFIRM, HELD, matrices
from .recase_report import load


ATTACKS = ("en", "de", "de_delete")


def claims(hit):
    return [code(hit, alpha) for alpha in ALPHAS]


def live_check(x, book):
    return from_app(app._decode(app._assignment(x, book), np.arange(len(x))))


def result(x, book, check):
    t = time.process_time_ns()
    p, full = production.ranks_for_book(x, book)
    ms = (time.process_time_ns() - t) / 1e6
    best = p.min()
    winners = np.flatnonzero(p == best)
    hit = Hit(best, int(winners[0]), len(winners) != 1) if best <= max(ALPHAS) else Hit()
    if not np.all(p[~full] == 1.) or not np.all(full[p <= .01]):
        raise ArithmeticError("uncertified rank decision")
    if check:
        previous = rank17(x, book)
        if claims(previous) != claims(hit) or abs(hit.p-previous.p) > 1e-14:
            raise ArithmeticError("rank decision does not reproduce the original implementation")
    return claims(hit), ms, int(full.sum())


def inputs(cache):
    folder = cache / "s1d" / "deu"
    report, truth, previous = load(folder)
    checkpoint = json.loads((HERE / "results" / "recase_deu.json").read_text())["run"]
    # Timing and zip bytes can change when users regenerate the S1d cache.
    run = report["run"]
    for k in ("seeds", "alpha", "modes"):
        if run[k] != checkpoint[k]:
            raise ValueError(f"S1d {k} changed")
    for k in ("inputs", "source_rows_sha256", "vector_sha256", "group_indexes"):
        if run["inputs"][k] != checkpoint["inputs"][k]:
            raise ValueError(f"S1d inputs {k} changed")
    arrays, manifest = matrices(folder)
    locs = manifest["group_indexes"]
    masks = design.attacks("deu", N, manifest["inputs"]["pairs"]//N)["delete"].keep[locs]
    lang_id = design.lang_id("deu")
    sent = np.random.default_rng([38221, lang_id]).permutation(np.arange(HELD) % app.COUNT)
    if not np.array_equal(sent, truth[:, 0]):
        raise ValueError("the S1d message sequence changed")
    blank = np.random.default_rng([38222, lang_id]).permuted(
        np.broadcast_to(np.arange(N), (HELD, N)), axis=1)
    return arrays, masks, sent, blank, previous[:, :, 0], run


def measure(cache):
    arrays, masks, sent, blank, previous, run = inputs(cache)
    books = [np.random.default_rng(seed).standard_normal((app.COUNT, 6, 384)) for seed in SEEDS]
    dims = (HELD, len(SEEDS), len(CONFIRM), len(ATTACKS), 2)
    y = np.full((*dims, len(ALPHAS)), MISS, dtype=np.int8)
    latency = np.full(dims, np.nan)
    completed = np.full(dims, -1, dtype=np.int8)
    rank_checks = live_checks = 0
    start = time.process_time()
    for i, target in enumerate(sent):
        for si, book in enumerate(books):
            for vi, mode in enumerate(CONFIRM):
                x = arrays["en", mode][i]
                z = arrays["de", mode][i]
                order = app._assignment(x, book).orders[target]
                clean = live_check(x[order], book)
                if not clean.exact or claims(clean) != [target]*len(ALPHAS):
                    raise ArithmeticError("S1d used a different clean sender")
                check = i < 16
                refused = False
                for ci, attack in enumerate(ATTACKS):
                    for side, ids in enumerate((blank[i], order)):
                        received = (x if ci == 0 else z)[ids if ci < 2 else ids[masks[i, ids]]]
                        key = (i, si, vi, ci, side)
                        if ci:
                            old = claims(live_check(received, book))
                            if old != previous[i, si, vi, ci-1, side].tolist():
                                raise ArithmeticError("S1d live decision changed")
                            live_checks += 1
                        if side and refused:
                            y[key] = REFUSED
                            continue
                        value, latency[key], completed[key] = result(received, book, check)
                        rank_checks += int(check)
                        if ci == 0 and side and value != [int(target)]*len(ALPHAS):
                            refused = True
                            value = REFUSED
                        y[key] = value
        if i+1 == 16 or (i+1) % 64 == 0:
            print("S1e", i+1, "/", HELD, "CPU", round(time.process_time()-start, 3),
                  "comparisons", rank_checks, live_checks, flush=True)
    stats = dict(app_sha256=sha(Path(app.__file__)), rank_sha256=sha(Path(production.__file__)),
                 observations_sha256=run["data_sha256"], seeds=SEEDS, modes=CONFIRM,
                 channels=ATTACKS, alpha=ALPHAS, negative_first=True,
                 rank_checks=rank_checks, live_checks=live_checks, cpu_s=time.process_time()-start,
                 decisions_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    folder = cache / "s1e"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / "scores.npz", y=y, latency=latency, completed=completed, truth=sent)
    save(folder / "run.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    measure(parser.parse_args().cache)
