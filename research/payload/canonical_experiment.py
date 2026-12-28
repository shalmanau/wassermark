"""One fixed S1c book per seed. Materialize all 17 contenders on each test case."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time, process_time_ns

import numpy as np

from research.assignment import design
from wassermark import live_mark as app
from . import canonical_controls as methods
from .canonical_controls import ALPHAS, TESTS, Hit
from .canonical_data import N, SIZE, LANGUAGES, heldout, prepare, sha, save
from .live import SEEDS, rendered


CONDITIONS = ("en", "trans", "trans_delete", "trans_swap", "shuffle")
MISS, TIE, REFUSED = 17, 18, 19


def code(hit, alpha):
    if not hit.accepted(alpha):
        return MISS
    return TIE if hit.ambiguous else hit.code


def read(channel, texts, name):
    if name == "live":
        return methods.from_app(channel.detect(texts))
    try:
        x = channel._vectors(texts)
    except app.MarkError:
        return Hit()
    if name == "raw17":
        return methods.raw17(x, channel.book)
    if name == "rank17":
        return methods.rank17(x, channel.book)
    raise ValueError(name)


def send(channel, items, base, target, name):
    visible = rendered(items[base], numbered=True)
    number = None if target == app.COUNT - 1 else target
    try:
        if name != "raw17":
            text, sent = channel.mark(visible, number)
            if sent["number"] != number or not sent["exact"] or sent["ambiguous"]:
                raise ArithmeticError("the live encoder issued an inconsistent claim")
            lookup = {s: i for i, s in enumerate(items)}
            order = np.array([lookup[s] for s in app.parse_lines(text)])
        else:
            x = channel._vectors(visible)
            scores = methods.projections(x, channel.book)
            if scores is None:
                return None
            order = base[np.argsort(scores[target])]
    except app.MarkError:
        return None
    if not np.array_equal(np.sort(order), np.arange(N)):
        raise ArithmeticError("sender changed the item set")
    # Apply the same unaltered self-consistency requirement to the two controls.
    if name != "live":
        hit = read(channel, rendered(items[order]), name)
        if code(hit, min(ALPHAS)) != target:
            return None
    return order


def edits(data, i, order, condition, masks, group):
    if condition.startswith("trans"):
        texts = data["trans"][i]
    else:
        texts = data["en"][i]
    attack = {"trans_delete": "delete", "trans_swap": "swap", "shuffle": "shuffle"}.get(
        condition, "none")
    keep = masks[attack].keep[group, order]
    swap = masks[attack].positions[group]
    return texts[order[keep][swap]]


def inputs(lang):
    chosen = np.random.default_rng([38221, design.lang_id(lang)]).permutation(
        np.arange(SIZE) % app.COUNT)
    rng = np.random.default_rng([38222, design.lang_id(lang)])
    perm = rng.permuted(np.broadcast_to(np.arange(N), (SIZE, N)), axis=1)
    return chosen, perm


def score_one(data, i, source_group, channel, base, truth, masks):
    decisions = np.full((len(TESTS), len(CONDITIONS), 2, len(ALPHAS)), MISS, dtype=np.int8)
    timing = np.zeros((len(TESTS), 2), dtype=float)
    orders = {}
    for ti, name in enumerate(TESTS):
        t = process_time_ns()
        marked = send(channel, data["en"][i], base, truth, name)
        timing[ti, 0] = (process_time_ns() - t) / 1e6
        orders[name] = marked
        for ci, condition in enumerate(CONDITIONS):
            for side, order in enumerate((base, marked)):
                if order is None:
                    decisions[ti, ci, side] = REFUSED
                    continue
                keep = edits(data, i, order, condition, masks, source_group)
                visible = rendered(keep, numbered=bool(side))
                t = process_time_ns()
                hit = read(channel, visible, name)
                if condition == "en" and not side:
                    timing[ti, 1] = (process_time_ns() - t) / 1e6
                answer = [code(hit, alpha) for alpha in ALPHAS]
                if condition == "en" and side and answer != [truth] * len(ALPHAS):
                    raise ArithmeticError("incorrect clean identifier after sending")
                decisions[ti, ci, side] = answer
    if orders["rank17"] is not None and not np.array_equal(orders["rank17"], orders["live"]):
        raise ArithmeticError("the same source field must embed the same order")
    return decisions, timing


def stamp(meta):
    engine = hashlib.sha256()
    for path in (Path(__file__), Path(methods.__file__), Path(app.__file__)):
        engine.update(path.read_bytes())
    engine.update(meta["encoding"]["vectors_sha256"].encode())
    engine.update(meta["source_rows_sha256"].encode())
    return engine.hexdigest()[:16]


def run(lang, data, meta, enc, folder):
    truth, base = inputs(lang)
    masks = design.attacks(lang, N, meta["inputs"]["pairs"]//N)
    raw = folder / "decisions" / stamp(meta)
    raw.mkdir(parents=True, exist_ok=True)
    records, timing, cpu = [], [], 0.0
    for seed in SEEDS:
        book = np.random.default_rng(seed).standard_normal((app.COUNT, 6, 384))
        channel = app.ListChannel(enc, book, words_only=True)
        for start in range(0, SIZE, 32):
            path = raw / f"part-{seed}-{start:03}.npz"
            if not path.exists():
                t = process_time()
                sample = [score_one(data, i, meta["group_indexes"][i], channel,
                                    base[i], int(truth[i]), masks)
                          for i in range(start, min(start+32, SIZE))]
                z, times = zip(*sample, strict=True)
                tmp = path.with_suffix(".partial.npz")
                np.savez(tmp, decisions=np.stack(z), latency=np.stack(times), cpu_s=process_time()-t)
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as pack:
                records.append(pack["decisions"])
                timing.append(pack["latency"])
                cpu += float(pack["cpu_s"])
            if (start+32)%128 == 0:
                print(lang, seed, start+32, "/", SIZE, round(cpu, 2), "CPU s", flush=True)
    out = np.concatenate(records).reshape(len(SEEDS), SIZE, len(TESTS), len(CONDITIONS), 2, len(ALPHAS))
    elapsed = np.concatenate(timing).reshape(len(SEEDS), SIZE, len(TESTS), 2)
    if np.any((out < 0) | (out > REFUSED)) or np.any(out[..., 0, :] == REFUSED):
        raise ArithmeticError("invalid decision ID")
    if np.any((out[..., 1] < MISS) & (out[..., 0] != out[..., 1])):
        raise ArithmeticError("nested thresholds changed a decoded identifier")
    np.savez(raw / "all.npz", decisions=out, times=elapsed, truth=truth, cpu_s=cpu)
    index = dict(app_sha256=sha(Path(app.__file__)), experiment=stamp(meta),
                 decisions_sha256=hashlib.sha256(out.tobytes()).hexdigest(),
                 seeds=SEEDS, tests=TESTS, conditions=CONDITIONS, alphas=ALPHAS, manifest=meta)
    save(folder / "run.json", index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    args = parser.parse_args()
    for language, articles, selection in heldout(args.corpus, args.source):
        if language not in args.languages:
            continue
        path = args.cache / language
        encoder, info = prepare(articles, selection, path)
        if info != json.loads((path / "manifest.json").read_text()):
            raise ValueError("the cache manifest changed")
        run(language, articles, info, encoder, path)
