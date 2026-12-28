"""S1d paired factorial trial. Reuse an assignment table for all received orders."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from research.assignment import design
from wassermark import live_mark as app
from wassermark.fractional import position_map, represent
from . import canonical_data as base
from .canonical_controls import ALPHAS, from_app
from .canonical_experiment import MISS, REFUSED, code
from .live import COUNT, N, SEEDS, edits, rendered
from .recase import VIEWS
from .recase_data import CONFIRM, HELD, matrices, source_deu


CHANNELS = ("de", "de_delete")
COMBOS = {**{k: (k, k) for k in (*VIEWS, "raw")},
          "raw_C": ("raw", "C"), "C_raw": ("C", "raw")}
IDENTITY = np.arange(N)


@dataclass
class Active:
    orders: np.ndarray
    fields: np.ndarray
    weights: np.ndarray

    def detect(self, order):
        parts = np.einsum("kmj,mj->km", self.fields[:, order], self.weights)
        return app._decode(app.Assignment(self.orders, parts.sum(axis=1), parts), order)


class Surface:
    """Same row sorting, geometry, weights and exact decoding as ListChannel."""

    def __init__(self, x, texts, raw):
        m = len(x)
        names = [s if raw else base.key(s) for s in texts]
        valid = all(names) and len(set(names)) == len(names) and max(map(len, texts)) <= 500
        self.x = x
        self.order = np.array(sorted(range(m), key=lambda i: x[i].tobytes()))
        self.inverse = self.order.argsort()
        self.rows = represent(x[self.order], "U") if valid else None
        self.design = position_map(m, 6)
        c = self.design - self.design.mean(axis=0)
        self.weights = c / np.linalg.norm(c)
        if rendered(texts, numbered=True) != list(texts) or rendered(texts) != list(texts):
            raise ArithmeticError("visible boundaries changed")
        self.vectors = dict(zip(names, x, strict=True))
        self.raw = raw
        self.texts = texts

    def encode(self, text):
        return self.vectors[text]

    def bind(self, book):
        if self.rows is None:
            return None
        field = self.rows @ book.transpose(0, 2, 1)
        cells = field @ self.design.T
        orders = np.empty((app.COUNT, len(self.x)), dtype=np.int64)
        for k, table in enumerate(cells):
            row, col = linear_sum_assignment(table, maximize=True)
            orders[k, col] = self.order[row]
        return Active(orders, field[:, self.inverse], self.weights)

    def verify(self, book, active, order):
        channel = app.ListChannel(self, book, words_only=not self.raw)
        received = channel.detect(rendered(self.texts[order], numbered=True))
        if active is None:
            if received["detected"]:
                raise ArithmeticError("application did not abstain")
            return
        if received != active.detect(order):
            raise ArithmeticError("cached scoring differs from the live API")


def contrast(x, y):
    """Mean pairwise cosine and centered polar transfer coefficient."""
    a, b = represent(x, "U"), represent(y, "U")
    if a is None or b is None:
        return np.full(2, np.nan)
    xc = np.array(x, dtype=float)
    yc = np.array(y, dtype=float)
    xc /= np.linalg.norm(xc, axis=1, keepdims=True)
    yc /= np.linalg.norm(yc, axis=1, keepdims=True)
    return np.array([np.sum(xc*yc)/len(x),
                     np.sum((a-a.mean(axis=0))*(b-b.mean(axis=0)))/(len(x)-1)])


def draws(i, stage, fixed):
    for si, seed in enumerate(SEEDS):
        if stage == "pilot":
            rng = np.random.default_rng([38117, seed, i])
            for target in range(app.COUNT):
                baseline = rng.permutation(N)
                rng.permutation(N)  # Match the unused full shuffle in S1-live.
                book = rng.standard_normal((app.COUNT, 6, 384))
                yield si, target, target, baseline, book
        else:
            target, baseline, book = fixed
            yield si, 0, int(target[i]), baseline[i], book[si]


def reduced(order, keep):
    mask = np.ones(N, dtype=bool)
    mask[keep] = False
    return np.searchsorted(keep, order[~mask[order]])


def trial(data, arrays, i, stage, keep, fixed):
    combos = COMBOS if stage == "pilot" else {name: COMBOS[name] for name in CONFIRM}
    width = app.COUNT if stage == "pilot" else 1
    surfaces, unique, index = [], {}, {}

    def fetch(lang, view, side):
        row = arrays[lang, view][i, side]
        text = data[lang][i, side]
        label = (lang, len(row), view == "raw", row.tobytes())
        if label not in unique:
            unique[label] = len(surfaces)
            surfaces.append(Surface(row, text, view == "raw"))
        return unique[label]

    geo = []
    for label, (a, b) in combos.items():
        index[label] = (fetch("en", a, IDENTITY), fetch("de", b, IDENTITY), fetch("de", b, keep))
        geo.append(contrast(arrays["en", a][i], arrays["de", b][i]))

    decisions = np.full((len(SEEDS), width, len(combos), len(CHANNELS), 2, len(ALPHAS)), MISS, dtype=np.int8)
    checks = 0
    for si, rep, truth, base_order, book in draws(i, stage, fixed):
        bound = [s.bind(book) for s in surfaces]
        if si == 0 and rep == 0:
            for surface, active in zip(surfaces, bound, strict=True):
                perm = base_order if len(surface.x) == N else reduced(base_order, keep)
                surface.verify(book, active, perm)
                checks += 1
                if active is not None:
                    surface.verify(book, active, active.orders[truth])
                    checks += 1
        sent = {}
        cache = {}
        base_lost = reduced(base_order, keep)
        for vi, label in enumerate(combos):
            sender, full, short = index[label]
            if sender not in sent:
                source = bound[sender]
                sent[sender] = None
                if source is not None:
                    order = source.orders[truth]
                    claim = from_app(source.detect(order))
                    if claim.exact and code(claim, .01) == truth:
                        sent[sender] = (order, reduced(order, keep))
            for ci, reader in enumerate((full, short)):
                received = bound[reader]
                baseline = base_order if ci == 0 else base_lost
                marked = None if sent[sender] is None else sent[sender][ci]
                for side, order in enumerate((baseline, marked)):
                    if order is None:
                        decisions[si, rep, vi, ci, side] = REFUSED
                    elif received is not None:
                        lookup = reader, order.tobytes()
                        if lookup not in cache:
                            hit = from_app(received.detect(order))
                            cache[lookup] = tuple(code(hit, alpha) for alpha in ALPHAS)
                        decisions[si, rep, vi, ci, side] = cache[lookup]
    return decisions, np.stack(geo), checks


def run(args):
    stage = "deu" if args.deu else "pilot"
    folder = args.cache / "s1d" / stage
    arrays, summary = matrices(folder)
    if stage == "pilot":
        data, _ = base.pilot(args.corpus)
        masks, _, _ = edits()
        keep = [np.setdiff1d(IDENTITY, holes) for holes in masks]
        truth = np.broadcast_to(np.arange(app.COUNT), (COUNT, app.COUNT))
        fixed = None
    else:
        if not json.loads(args.gate.read_text())["continue"]:
            raise ValueError("S1d pilot did not pass")
        data, selected = source_deu(args.corpus, args.deu)
        if selected["group_indexes"] != summary["group_indexes"]:
            raise ValueError("changed DE selection")
        masks = design.attacks("deu", N, summary["inputs"]["pairs"]//N)["delete"].keep
        keep = [np.flatnonzero(masks[j]) for j in summary["group_indexes"]]
        ids = design.lang_id("deu")
        truth = np.random.default_rng([38221, ids]).permutation(np.arange(HELD)%app.COUNT)
        baseline = np.random.default_rng([38222, ids]).permuted(
            np.broadcast_to(IDENTITY, (HELD, N)), axis=1)
        books = [np.random.default_rng(seed).standard_normal((app.COUNT, 6, 384)) for seed in SEEDS]
        fixed = (truth, baseline, books)
        truth = truth[:, None]
    stamp = hashlib.sha256(Path(__file__).read_bytes()+Path(app.__file__).read_bytes()
                           +(folder / "views.json").read_bytes()).hexdigest()[:16]
    out = folder / ("runs-" + stamp)
    out.mkdir(exist_ok=True, parents=True)
    elapsed, checks = 0., 0
    all_y, geometry = [], []
    for i, ids in enumerate(keep):
        path = out / f"case-{i:03}.npz"
        if not path.exists():
            t = time.process_time()
            decisions, geo, reference = trial(data, arrays, i, stage, ids, fixed)
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp, y=decisions, geo=geo, checks=reference, cpu_s=time.process_time()-t)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as pack:
            all_y.append(pack["y"])
            geometry.append(pack["geo"])
            checks += int(pack["checks"])
            elapsed += float(pack["cpu_s"])
        if (i+1) % 14 == 0 or i+1 == len(keep):
            print(stage, i+1, "/", len(keep), round(elapsed, 2), "CPU s", flush=True)
    destination = folder / "observations.npz"
    np.savez(destination, y=np.stack(all_y), geometry=np.stack(geometry), truth=truth,
             cpu_s=elapsed, checks=checks)
    state = dict(app_sha256=base.sha(Path(app.__file__)), experiment_version=stamp,
                 data_sha256=base.sha(destination), stage=stage, seeds=SEEDS, alpha=ALPHAS,
                 modes=list(COMBOS if stage == "pilot" else CONFIRM))
    base.save(folder / "run.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--deu", type=Path, help="After pilot gate only. Original H5c jsonl directory")
    parser.add_argument("--gate", type=Path, default=base.HERE / "results" / "recase_pilot.json")
    run(parser.parse_args())
